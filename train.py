"""
Training Script for MobileNetV4 Rice Variety Classification
Optimized for high accuracy with advanced training techniques
"""

import tensorflow as tf
import keras
from keras import mixed_precision
import json
import sys
import numpy as np
from pathlib import Path
import argparse
from datetime import datetime
import matplotlib.pyplot as plt
from mobilenetv4 import create_mobilenetv4_model, create_mobilenetv3_model, convert_to_tflite
from preprocess import load_dataset_info

# Windows consoles default to cp1252, which cannot print ✓
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class RiceDataGenerator(keras.utils.Sequence):
    """Custom data generator for efficient loading"""
    def __init__(self, data_info, data_dir, batch_size=32, shuffle=True, augment=False, **kwargs):
        super().__init__(**kwargs)
        self.data = data_info
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.indexes = np.arange(len(self.data))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.data) / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_data = [self.data[k] for k in indexes]
        X, y = self._generate_batch(batch_data)
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def _generate_batch(self, batch_data):
        X = np.zeros((len(batch_data), 224, 224, 3), dtype=np.float32)
        y = np.zeros((len(batch_data),), dtype=np.int32)

        for i, item in enumerate(batch_data):
            img_path = self.data_dir / item['path']
            img = tf.io.read_file(str(img_path))
            img = tf.image.decode_image(img, channels=3, expand_animations=False)
            img = tf.image.resize(img, (224, 224))
            img = tf.cast(img, tf.float32) / 255.0

            if self.augment:
                img = self._augment(img)

            X[i] = img.numpy()
            y[i] = item['variety_id']

        return X, y

    def _augment(self, img):
        """Data augmentation for training"""
        # Random flip
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)

        # Random rotation (small angles)
        img = tf.image.rot90(img, k=np.random.randint(0, 4))

        # Random brightness
        img = tf.image.random_brightness(img, 0.2)

        # Random contrast
        img = tf.image.random_contrast(img, 0.8, 1.2)

        # Random saturation
        img = tf.image.random_saturation(img, 0.8, 1.2)

        # Clip to valid range
        img = tf.clip_by_value(img, 0.0, 1.0)

        return img


def create_optimized_callbacks(model_dir, model_name):
    """Create callbacks for training optimization"""
    callbacks = []

    # Model checkpoint - save best model
    checkpoint_path = model_dir / f'{model_name}_best.keras'
    callbacks.append(
        keras.callbacks.ModelCheckpoint(
            str(checkpoint_path),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
    )

    # Early stopping with patience
    callbacks.append(
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
    )

    # (Learning rate is driven by the warmup + cosine schedule in train_model,
    # so there is no ReduceLROnPlateau here)

    # TensorBoard logging
    log_dir = model_dir / 'logs' / datetime.now().strftime('%Y%m%d-%H%M%S')
    callbacks.append(
        keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1
        )
    )

    # CSV logger
    csv_path = model_dir / f'{model_name}_training_log.csv'
    callbacks.append(
        keras.callbacks.CSVLogger(str(csv_path))
    )

    return callbacks


def build_training_pipeline(data_dir, batch_size=32):
    """Build data pipeline"""
    data_dir = Path(data_dir)

    dataset_info = load_dataset_info(data_dir)

    # Create generators
    train_gen = RiceDataGenerator(
        dataset_info['train'],
        data_dir,
        batch_size=batch_size,
        shuffle=True,
        augment=True
    )

    val_gen = RiceDataGenerator(
        dataset_info['val'],
        data_dir,
        batch_size=batch_size,
        shuffle=False,
        augment=False
    )

    test_gen = RiceDataGenerator(
        dataset_info['test'],
        data_dir,
        batch_size=batch_size,
        shuffle=False,
        augment=False
    )

    return train_gen, val_gen, test_gen, dataset_info


def plot_training_history(history, save_path):
    """Plot and save training history"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")


def train_model(data_dir,
                output_dir='.',
                model_name='mobilenetv4_rice',
                epochs=100,
                batch_size=32,
                learning_rate=0.0003,
                use_mixed_precision=True,
                width_multiplier=1.0,
                backbone='mobilenetv4'):
    """
    Train MobileNetV4 for rice variety classification

    Args:
        data_dir: Directory with preprocessed data
        output_dir: Directory to save models and logs
        model_name: Name for saved models
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Initial learning rate
        use_mixed_precision: Use mixed precision training (faster on modern GPUs)
        width_multiplier: Width multiplier for model size (mobilenetv4 only)
        backbone: 'mobilenetv4' (trained from scratch) or
                  'mobilenetv3' (ImageNet-pretrained MobileNetV3-Large)
    """
    # Setup
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Enable mixed precision for faster training
    if use_mixed_precision:
        mixed_precision.set_global_policy('mixed_float16')
        print("Mixed precision training enabled")

    # Load data
    print("Loading dataset...")
    train_gen, val_gen, test_gen, dataset_info = build_training_pipeline(
        data_dir,
        batch_size=batch_size
    )

    num_classes = len(dataset_info['varieties'])

    print("\nDataset loaded:")
    print(f"  Classes: {num_classes}")
    print(f"  Training samples: {len(dataset_info['train'])}")
    print(f"  Validation samples: {len(dataset_info['val'])}")
    print(f"  Test samples: {len(dataset_info['test'])}")

    # Create model
    if backbone == 'mobilenetv3':
        print("\nCreating ImageNet-pretrained MobileNetV3-Large model...")
        model = create_mobilenetv3_model(num_classes=num_classes, dropout_rate=0.3)
        # Rebuilds the same architecture for TFLite export (weights are copied in)
        build_fn = lambda: create_mobilenetv3_model(  # noqa: E731
            num_classes=num_classes, dropout_rate=0.3, weights=None)
    else:
        print("\nCreating MobileNetV4 model...")
        model = create_mobilenetv4_model(
            num_classes=num_classes,
            width_multiplier=width_multiplier,
            dropout_rate=0.3
        )
        build_fn = None

    # Learning rate: linear warmup for the first epoch, then cosine decay to
    # 1% of the peak. Avoids the large early updates that destabilised training.
    steps_per_epoch = len(train_gen)
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0,
        decay_steps=max(1, (epochs - 1) * steps_per_epoch),
        alpha=0.01,
        warmup_target=learning_rate,
        warmup_steps=steps_per_epoch
    )

    # Compile model with advanced optimizer
    optimizer = keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=1e-5
    )

    # Use sparse categorical crossentropy loss
    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=False)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=[
            'accuracy',
            keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top_5_accuracy')
        ]
    )

    # Display model info
    print("\nModel architecture:")
    model.summary()

    # Create callbacks
    callbacks = create_optimized_callbacks(output_dir, model_name)

    # Train model
    print(f"\nStarting training for {epochs} epochs...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = model.evaluate(test_gen, verbose=1)

    print("\nTest Results:")
    print(f"  Loss: {test_results[0]:.4f}")
    print(f"  Accuracy: {test_results[1]:.4f}")
    print(f"  Top-5 Accuracy: {test_results[2]:.4f}")

    # Save final model
    final_model_path = output_dir / f'{model_name}_final.keras'
    model.save(str(final_model_path))
    print(f"\nFinal model saved to {final_model_path}")

    # Save as TensorFlow Lite for mobile deployment
    # (don't let a conversion failure discard the plot/info below)
    tflite_path = output_dir / f'{model_name}.tflite'
    try:
        tflite_model = convert_to_tflite(model, build_fn=build_fn)
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print(f"TensorFlow Lite model saved to {tflite_path}")
    except Exception as e:
        print(f"WARNING: TensorFlow Lite conversion failed: {e}")

    # Plot training history
    plot_path = output_dir / f'{model_name}_training_history.png'
    plot_training_history(history, plot_path)

    # Save training info
    training_info = {
        'model_name': model_name,
        'backbone': backbone,
        'num_classes': num_classes,
        'varieties': dataset_info['varieties'],
        'epochs_trained': len(history.history['loss']),
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'width_multiplier': width_multiplier,
        'test_accuracy': float(test_results[1]),
        'test_top5_accuracy': float(test_results[2]),
        'test_loss': float(test_results[0]),
        'best_val_accuracy': float(max(history.history['val_accuracy'])),
        'timestamp': datetime.now().isoformat()
    }

    info_path = output_dir / f'{model_name}_info.json'
    with open(info_path, 'w') as f:
        json.dump(training_info, f, indent=2)
    print(f"Training info saved to {info_path}")

    print("\n✓ Training complete!")
    return model, history, training_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train MobileNetV4 for rice classification')
    parser.add_argument(
        '--data_dir', type=str, required=True,
        help='Directory with preprocessed data')
    parser.add_argument(
        '--output_dir', type=str, default='.',
        help='Directory to save models')
    parser.add_argument(
        '--model_name', type=str, default=None,
        help='Name for the trained model (default: <backbone>_rice)')
    parser.add_argument(
        '--epochs', type=int, default=100,
        help='Number of training epochs')
    parser.add_argument(
        '--batch_size', type=int, default=32,
        help='Batch size')
    parser.add_argument(
        '--learning_rate', type=float, default=0.0003,
        help='Peak learning rate (after warmup)')
    parser.add_argument(
        '--width_multiplier', type=float, default=1.0,
        help='Width multiplier for model (mobilenetv4 only)')
    parser.add_argument(
        '--backbone', type=str, default='mobilenetv4',
        choices=['mobilenetv4', 'mobilenetv3'],
        help='mobilenetv4 (from scratch) or mobilenetv3 (ImageNet-pretrained)')
    parser.add_argument(
        '--no_mixed_precision', action='store_true',
        help='Disable mixed precision training')

    args = parser.parse_args()
    if args.model_name is None:
        args.model_name = f'{args.backbone}_rice'

    train_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        use_mixed_precision=not args.no_mixed_precision,
        width_multiplier=args.width_multiplier,
        backbone=args.backbone
    )
