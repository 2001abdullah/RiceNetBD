"""
Classify rice grain images with a trained model.
Applies the same segmentation + resize used in preprocess.py, so raw
photos can be passed in directly.

Usage:
    python predict.py path/to/image.jpg
    python predict.py path/to/folder          (all images in the folder)
    python predict.py dataset/"brri dhan 99"  (folder named after a variety
                                               also reports accuracy)
"""

import sys
import json
import argparse
from pathlib import Path

import cv2
import numpy as np

# Windows consoles default to cp1252, which cannot print ✓/✗
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

IMAGE_EXTS = {'.jpg', '.jpeg', '.png'}


def load_class_names(info_path):
    with open(info_path, 'r') as f:
        varieties = json.load(f)['varieties']
    # Order by id so index i of the model output maps to the right name
    return [name for name, v in sorted(varieties.items(), key=lambda kv: kv[1]['id'])]


def load_classifier(model_path):
    """
    Load a trained model and return a function mapping one prepared image
    (224x224x3 RGB in [0, 1]) to class probabilities.
    .pt files are timm MobileNetV4 checkpoints, anything else is Keras.
    """
    if Path(model_path).suffix == '.pt':
        import torch
        from train_timm import load_timm_checkpoint

        model, ckpt = load_timm_checkpoint(model_path)
        mean = np.array(ckpt['mean'], dtype=np.float32)
        std = np.array(ckpt['std'], dtype=np.float32)

        def predict_fn(img):
            x = torch.from_numpy(((img - mean) / std).transpose(2, 0, 1)[None])
            with torch.no_grad():
                return torch.softmax(model(x), dim=1)[0].numpy()
        return predict_fn

    import keras
    import mobilenetv4  # noqa: F401  registers custom layers for loading

    model = keras.models.load_model(model_path)
    return lambda img: model.predict(np.expand_dims(img, axis=0), verbose=0)[0]


def prepare_image(preprocessor, image_path):
    """Same steps as training: segment, resize onto black canvas, RGB, [0, 1]"""
    processed = preprocessor.segment_grain_adaptive(image_path)
    processed = preprocessor.resize_normalize(processed)
    if processed is None:
        return None
    processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    return processed.astype(np.float32) / 255.0


def main():
    parser = argparse.ArgumentParser(description='Classify rice grain images')
    parser.add_argument('input', type=str, help='Image file or folder of images')
    parser.add_argument(
        '--model', type=str,
        default='./models/mobilenetv4_rice/mobilenetv4_rice_best.keras',
        help='Trained model: .keras (Keras backbones) or .pt (timm MobileNetV4)')
    parser.add_argument(
        '--info', type=str, default='./data/preprocessed/dataset_info.json',
        help='dataset_info.json with the class names')
    parser.add_argument('--top_k', type=int, default=3, help='Predictions to show per image')
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"✗ Path not found: {input_path.resolve()}")
        return 1
    if input_path.is_dir():
        images = sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    else:
        images = [input_path]
    if not images:
        print(f"No images found in {input_path}")
        return 1

    class_names = load_class_names(args.info)

    from preprocess import RiceImagePreprocessor

    print(f"Loading model from: {args.model}")
    predict_fn = load_classifier(args.model)
    preprocessor = RiceImagePreprocessor('.', '.', target_size=(224, 224))

    correct = total = 0
    for img_path in images:
        img = prepare_image(preprocessor, img_path)
        if img is None:
            print(f"✗ Could not read {img_path}")
            continue

        probs = predict_fn(img)
        top = np.argsort(probs)[::-1][:args.top_k]
        predicted = class_names[top[0]]

        # If the image sits in a folder named after a variety, score it
        true_label = img_path.parent.name
        if true_label in class_names:
            total += 1
            ok = predicted == true_label
            correct += ok
            mark = "✓" if ok else f"✗ (actual: {true_label})"
        else:
            mark = ""

        print(f"\n{img_path.name}: {predicted} {probs[top[0]]:.1%} {mark}")
        for i in top[1:]:
            print(f"    {class_names[i]}: {probs[i]:.1%}")

    if total:
        print(f"\nAccuracy: {correct}/{total} = {correct / total:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
