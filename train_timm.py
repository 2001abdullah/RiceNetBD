"""
Training Script for official MobileNetV4 (timm, ImageNet-pretrained)
Fine-tunes a pretrained MobileNetV4 from timm on the preprocessed rice dataset.
Uses the same data, splits, schedule and output files as train.py so results
are directly comparable with the Keras models.
"""

import os
import sys
import csv
import json
import math
import argparse
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
import timm
import matplotlib.pyplot as plt

from preprocess import load_dataset_info

# Windows consoles default to cp1252, which cannot print ✓
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Hybrid variant: UIB blocks + Mobile MQA attention, as in the proposal
DEFAULT_TIMM_MODEL = 'mobilenetv4_hybrid_medium.e500_r224_in1k'


class RiceDataset(Dataset):
    """Preprocessed 224x224 grain images -> normalized CHW tensors"""
    def __init__(self, data_info, data_dir, mean, std, augment=False):
        self.data = data_info
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.color_jitter = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
        self.normalize = v2.Normalize(mean=mean, std=std)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        img = cv2.imread(str(self.data_dir / item['path']))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        if self.augment:
            # Same augmentations as the Keras pipeline: flips, 90° rotations, color
            if torch.rand(1) < 0.5:
                x = x.flip(2)
            if torch.rand(1) < 0.5:
                x = x.flip(1)
            x = torch.rot90(x, k=int(torch.randint(0, 4, (1,))), dims=(1, 2))
            x = self.color_jitter(x).clamp(0.0, 1.0)

        return self.normalize(x), item['variety_id']


class ExportWrapper(nn.Module):
    """
    Wraps the classifier so the exported model takes RGB in [0, 1] and returns
    class probabilities, like the Keras models (normalization is built in).
    ONNX input is NCHW; onnx2tf turns it into NHWC for TFLite.
    """
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        return F.softmax(self.model(x), dim=1)


def load_timm_checkpoint(path):
    """Rebuild a trained model from a checkpoint written by train_model"""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = timm.create_model(ckpt['timm_model'], pretrained=False,
                              num_classes=ckpt['num_classes'], drop_rate=ckpt['drop_rate'])
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt


def warmup_cosine(step, warmup_steps, decay_steps, alpha=0.01):
    """LR multiplier: linear warmup, then cosine decay to alpha (matches train.py)"""
    if step < warmup_steps:
        return step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    return (1 - alpha) * 0.5 * (1 + math.cos(math.pi * progress)) + alpha


def run_epoch(model, loader, optimizer=None, scheduler=None):
    """One pass over loader; trains if an optimizer is given. Returns metrics."""
    training = optimizer is not None
    model.train(training)
    total_loss = correct = top5 = count = 0

    with torch.set_grad_enabled(training):
        for step, (x, y) in enumerate(loader, 1):
            logits = model(x)
            loss = F.cross_entropy(logits, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

            k = min(5, logits.shape[1])
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            top5 += (logits.topk(k, dim=1).indices == y[:, None]).any(1).sum().item()
            count += len(y)

            if training:
                print(f"\r  {step}/{len(loader)} - loss: {total_loss / count:.4f}"
                      f" - accuracy: {correct / count:.4f}", end='', flush=True)

    if training:
        print()
    return {'loss': total_loss / count, 'accuracy': correct / count,
            'top_5_accuracy': top5 / count}


def plot_training_history(history, save_path):
    """Plot and save training history (same layout as train.py)"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(history['accuracy'], label='Train Accuracy')
    axes[0].plot(history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history['loss'], label='Train Loss')
    axes[1].plot(history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training history plot saved to {save_path}")


def train_model(data_dir,
                output_dir='./models',
                model_name='timm_mobilenetv4_rice',
                epochs=100,
                batch_size=32,
                learning_rate=0.0003,
                timm_model=DEFAULT_TIMM_MODEL,
                early_stopping_patience=15):
    """
    Fine-tune an ImageNet-pretrained timm MobileNetV4 for rice classification

    Args:
        data_dir: Directory with preprocessed data
        output_dir: Directory to save models and logs
        model_name: Name for saved files
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Peak learning rate (after warmup)
        timm_model: timm model name, e.g. mobilenetv4_conv_small.e2400_r224_in1k
        early_stopping_patience: Epochs without val_loss improvement before stopping
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    # Load data
    print("Loading dataset...")
    dataset_info = load_dataset_info(data_dir)
    varieties = dataset_info['varieties']
    num_classes = len(varieties)
    class_names = [n for n, v in sorted(varieties.items(), key=lambda kv: kv[1]['id'])]

    print("\nDataset loaded:")
    print(f"  Classes: {num_classes}")
    print(f"  Training samples: {len(dataset_info['train'])}")
    print(f"  Validation samples: {len(dataset_info['val'])}")
    print(f"  Test samples: {len(dataset_info['test'])}")

    # Create model with pretrained ImageNet weights and a new classifier
    print(f"\nCreating pretrained {timm_model} ...")
    drop_rate = 0.3
    model = timm.create_model(timm_model, pretrained=True,
                              num_classes=num_classes, drop_rate=drop_rate)
    data_config = timm.data.resolve_data_config({}, model=model)
    mean, std = list(data_config['mean']), list(data_config['std'])
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {num_params:,}")

    num_workers = min(4, os.cpu_count() or 1)
    loader_args = dict(batch_size=batch_size, num_workers=num_workers,
                       persistent_workers=num_workers > 0)
    train_loader = DataLoader(
        RiceDataset(dataset_info['train'], data_dir, mean, std, augment=True),
        shuffle=True, **loader_args)
    val_loader = DataLoader(
        RiceDataset(dataset_info['val'], data_dir, mean, std), shuffle=False, **loader_args)
    test_loader = DataLoader(
        RiceDataset(dataset_info['test'], data_dir, mean, std), shuffle=False, **loader_args)

    # Same optimizer and warmup + cosine schedule as train.py
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: warmup_cosine(step, steps_per_epoch, max(1, (epochs - 1) * steps_per_epoch)))

    def checkpoint(state_dict):
        return {'timm_model': timm_model, 'num_classes': num_classes, 'drop_rate': drop_rate,
                'class_names': class_names, 'mean': mean, 'std': std,
                'state_dict': state_dict}

    best_path = output_dir / f'{model_name}_best.pt'
    log_path = output_dir / f'{model_name}_training_log.csv'
    history = {k: [] for k in ('accuracy', 'loss', 'val_accuracy', 'val_loss')}
    best_val_acc = -1.0
    best_val_loss = float('inf')
    best_loss_state = None
    epochs_without_improvement = 0

    print(f"\nStarting training for {epochs} epochs...")
    with open(log_path, 'w', newline='') as log_file:
        log = csv.writer(log_file)
        log.writerow(['epoch', 'accuracy', 'learning_rate', 'loss', 'top_5_accuracy',
                      'val_accuracy', 'val_loss', 'val_top_5_accuracy'])

        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            lr = optimizer.param_groups[0]['lr']
            train_m = run_epoch(model, train_loader, optimizer, scheduler)
            val_m = run_epoch(model, val_loader)
            print(f"  val_loss: {val_m['loss']:.4f} - val_accuracy: {val_m['accuracy']:.4f}")

            log.writerow([epoch, train_m['accuracy'], lr, train_m['loss'],
                          train_m['top_5_accuracy'], val_m['accuracy'], val_m['loss'],
                          val_m['top_5_accuracy']])
            log_file.flush()
            for k in ('accuracy', 'loss'):
                history[k].append(train_m[k])
                history[f'val_{k}'].append(val_m[k])

            # Model checkpoint - save best model (by val_accuracy)
            if val_m['accuracy'] > best_val_acc:
                best_val_acc = val_m['accuracy']
                torch.save(checkpoint(model.state_dict()), best_path)
                print(f"  val_accuracy improved, saved {best_path.name}")

            # Early stopping on val_loss, restoring the best weights at the end
            if val_m['loss'] < best_val_loss:
                best_val_loss = val_m['loss']
                best_loss_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= early_stopping_patience:
                    print(f"Epoch {epoch + 1}: early stopping")
                    break

    print("Restoring model weights from the end of the best epoch (lowest val_loss).")
    model.load_state_dict(best_loss_state)

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_m = run_epoch(model, test_loader)
    print("\nTest Results:")
    print(f"  Loss: {test_m['loss']:.4f}")
    print(f"  Accuracy: {test_m['accuracy']:.4f}")
    print(f"  Top-5 Accuracy: {test_m['top_5_accuracy']:.4f}")

    # Save final model
    final_path = output_dir / f'{model_name}_final.pt'
    torch.save(checkpoint(model.state_dict()), final_path)
    print(f"\nFinal model saved to {final_path}")

    # Export ONNX (input: NCHW RGB in [0, 1], output: probabilities) for
    # conversion to TensorFlow Lite with export_tflite_timm.py
    onnx_path = output_dir / f'{model_name}.onnx'
    try:
        model.eval()
        torch.onnx.export(ExportWrapper(model, mean, std).eval(),
                          torch.zeros(1, 3, 224, 224), str(onnx_path),
                          input_names=['input'], output_names=['probabilities'],
                          opset_version=17, dynamo=False)
        print(f"ONNX model saved to {onnx_path}")
    except Exception as e:
        print(f"WARNING: ONNX export failed: {e}")

    # Plot training history
    plot_training_history(history, output_dir / f'{model_name}_training_history.png')

    # Save training info
    training_info = {
        'model_name': model_name,
        'backbone': 'timm_mobilenetv4',
        'timm_model': timm_model,
        'pretrained': 'imagenet',
        'num_classes': num_classes,
        'varieties': varieties,
        'epochs_trained': len(history['loss']),
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'num_parameters': num_params,
        'test_accuracy': test_m['accuracy'],
        'test_top5_accuracy': test_m['top_5_accuracy'],
        'test_loss': test_m['loss'],
        'best_val_accuracy': best_val_acc,
        'timestamp': datetime.now().isoformat()
    }
    info_path = output_dir / f'{model_name}_info.json'
    with open(info_path, 'w') as f:
        json.dump(training_info, f, indent=2)
    print(f"Training info saved to {info_path}")

    print("\n✓ Training complete!")
    return model, history, training_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Fine-tune pretrained timm MobileNetV4 for rice classification')
    parser.add_argument(
        '--data_dir', type=str, required=True,
        help='Directory with preprocessed data')
    parser.add_argument(
        '--output_dir', type=str, default='.',
        help='Directory to save models')
    parser.add_argument(
        '--model_name', type=str, default='timm_mobilenetv4_rice',
        help='Name for the model')
    parser.add_argument(
        '--timm_model', type=str, default=DEFAULT_TIMM_MODEL,
        help='timm model name, e.g. mobilenetv4_conv_small.e2400_r224_in1k')
    parser.add_argument(
        '--epochs', type=int, default=100,
        help='Number of training epochs')
    parser.add_argument(
        '--batch_size', type=int, default=32,
        help='Batch size')
    parser.add_argument(
        '--learning_rate', type=float, default=0.0003,
        help='Peak learning rate (after warmup)')

    args = parser.parse_args()

    train_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        timm_model=args.timm_model
    )
