"""
Main Execution Script for RiceNetBD - MobileNetV4 Rice Variety Classification
Complete pipeline from preprocessing to training and deployment
"""

import sys

# Windows consoles default to cp1252, which cannot print ✓/✗
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json
import argparse
from pathlib import Path
import subprocess


def check_dependencies():
    """Check and install required dependencies"""
    print("Checking dependencies...")

    try:
        import tensorflow as tf
        print(f"✓ TensorFlow: {tf.__version__}")
    except ImportError:
        print("✗ TensorFlow not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tensorflow"])

    try:
        import cv2
        print(f"✓ OpenCV: {cv2.__version__}")
    except ImportError:
        print("✗ OpenCV not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python"])

    try:
        import sklearn
        print(f"✓ scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("✗ scikit-learn not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])

    try:
        import tqdm
        print(f"✓ tqdm: {tqdm.__version__}")
    except ImportError:
        print("✗ tqdm not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tqdm"])

    try:
        import pypdf
        print(f"✓ pypdf: {pypdf.__version__}")
    except ImportError:
        print("✗ pypdf not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pypdf"])

    print("✓ All dependencies verified")


def validate_dataset_structure(data_dir):
    """Validate dataset directory structure"""
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"✗ Dataset directory not found: {data_path}")
        return False

    # Look for common rice variety directory structures
    subdirs = [d for d in data_path.iterdir() if d.is_dir()]

    if not subdirs:
        print(f"✗ No subdirectories found in {data_path}")
        print("Expected structure:")
        print("  dataset/")
        print("    BR64/")
        print("      image1.jpg")
        print("      image2.jpg")
        print("    BR65/")
        print("      ...")
        return False

    # Check if directories have images
    valid_dirs = 0
    for subdir in subdirs:
        images = (list(subdir.glob('*.jpg')) + list(subdir.glob('*.png')) +
                  list(subdir.glob('*.jpeg')))
        if images:
            print(f"✓ {subdir.name}: {len(images)} images")
            valid_dirs += 1
        else:
            print(f"✗ {subdir.name}: No images found")

    print(f"\nFound {valid_dirs} valid rice variety directories")
    return valid_dirs > 0


def run_preprocessing(input_dir, output_dir):
    """Run data preprocessing"""
    print("\n" + "="*60)
    print("STEP 1: DATA PREPROCESSING")
    print("="*60)

    from preprocess import RiceImagePreprocessor

    if not validate_dataset_structure(input_dir):
        print("Dataset validation failed. Please check your data structure.")
        return False

    preprocessor = RiceImagePreprocessor(
        input_dir=input_dir,
        output_dir=output_dir,
        target_size=(224, 224)
    )

    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print("Target size: 224x224")
    print("\nStarting preprocessing...")

    try:
        preprocessor.process_dataset(method='adaptive')
        print("\n✓ Preprocessing complete!")
        return True
    except Exception as e:
        print(f"\n✗ Preprocessing failed: {e}")
        return False


def run_training(data_dir, output_dir, model_name, config):
    """Run model training"""
    print("\n" + "="*60)
    print("STEP 2: MODEL TRAINING")
    print("="*60)

    try:
        # Import training module (PyTorch/timm for the official pretrained MobileNetV4)
        if config['backbone'] == 'timm_mobilenetv4':
            from train_timm import train_model
        else:
            from train import train_model

        print(f"Data directory: {data_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Model name: {model_name}")
        print("\nTraining configuration:")
        print(f"  Epochs: {config['epochs']}")
        print(f"  Batch size: {config['batch_size']}")
        print(f"  Learning rate: {config['learning_rate']}")
        print(f"  Backbone: {config['backbone']}")
        if config['backbone'] == 'timm_mobilenetv4':
            print(f"  timm model: {config['timm_model']}")
        else:
            print(f"  Width multiplier: {config['width_multiplier']}")
            print(f"  Mixed precision: {config['use_mixed_precision']}")

        # Create output directory
        model_output_dir = Path(output_dir) / model_name
        model_output_dir.mkdir(parents=True, exist_ok=True)

        print("\nStarting training...")

        # Train model
        if config['backbone'] == 'timm_mobilenetv4':
            model, history, training_info = train_model(
                data_dir=data_dir,
                output_dir=str(model_output_dir),
                model_name=model_name,
                epochs=config['epochs'],
                batch_size=config['batch_size'],
                learning_rate=config['learning_rate'],
                timm_model=config['timm_model']
            )
        else:
            model, history, training_info = train_model(
                data_dir=data_dir,
                output_dir=str(model_output_dir),
                model_name=model_name,
                epochs=config['epochs'],
                batch_size=config['batch_size'],
                learning_rate=config['learning_rate'],
                use_mixed_precision=config['use_mixed_precision'],
                width_multiplier=config['width_multiplier'],
                backbone=config['backbone']
            )
            history = history.history

        # Save configuration
        config_path = model_output_dir / 'training_config.json'
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        print("\n✓ Training complete!")
        print(f"Model saved to: {model_output_dir}")

        # Show training results
        print(f"\nBest validation accuracy: {max(history['val_accuracy']):.4f}")
        print(f"Best test accuracy: {training_info['test_accuracy']:.4f}")
        print(f"Test top-5 accuracy: {training_info['test_top5_accuracy']:.4f}")

        return True

    except Exception as e:
        print(f"\n✗ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_inference(model_path, sample_dir):
    """Test model inference on sample images"""
    print("\n" + "="*60)
    print("STEP 3: MODEL INFERENCE TEST")
    print("="*60)

    try:
        import tensorflow as tf
        import cv2
        import numpy as np
        from pathlib import Path

        # Load model
        print(f"Loading model from: {model_path}")
        import keras
        import mobilenetv4  # noqa: F401  registers custom layers for loading
        model = keras.models.load_model(model_path)

        # Load dataset info to get class names
        info_path = Path(model_path).parent / 'dataset_info.json'
        with open(info_path, 'r') as f:
            dataset_info = json.load(f)

        class_names = list(dataset_info['varieties'].keys())
        print(f"Loaded {len(class_names)} rice varieties")

        # Test on sample images
        sample_dir = Path(sample_dir)
        if not sample_dir.exists():
            print(f"Sample directory not found: {sample_dir}")
            return

        sample_images = list(sample_dir.glob('*.jpg')) + list(sample_dir.glob('*.png'))

        if not sample_images:
            print(f"No sample images found in {sample_dir}")
            return

        print(f"\nTesting on {len(sample_images)} sample images:")

        for img_path in sample_images[:5]:  # Test up to 5 images
            # Load and preprocess
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            img = img.astype(np.float32) / 255.0

            # Predict
            predictions = model.predict(np.expand_dims(img, axis=0), verbose=0)

            # Get top predictions
            top_k = 5
            top_indices = np.argsort(predictions[0])[-top_k:][::-1]

            print(f"\n{img_path.name}:")
            for i, idx in enumerate(top_indices):
                prob = predictions[0][idx]
                class_name = class_names[idx] if idx < len(class_names) else f"Class_{idx}"
                print(f"  {i+1}. {class_name}: {prob:.4f}")

    except Exception as e:
        print(f"Inference test failed: {e}")


def create_deployment_package(output_dir, model_name):
    """Create deployment package for mobile/web deployment"""
    print("\n" + "="*60)
    print("STEP 4: DEPLOYMENT PACKAGE")
    print("="*60)

    try:
        import tensorflow as tf
        from pathlib import Path

        model_dir = Path(output_dir) / model_name

        # Create deployment directory
        deploy_dir = Path(output_dir) / f"{model_name}_deploy"
        deploy_dir.mkdir(parents=True, exist_ok=True)

        # 1. Convert to TensorFlow Lite
        print("Converting to TensorFlow Lite...")
        model_path = model_dir / f"{model_name}_final.keras"
        import keras
        from mobilenetv4 import convert_to_tflite  # also registers custom layers for loading
        model = keras.models.load_model(model_path)

        tflite_model = convert_to_tflite(model, allow_select_tf_ops=True)
        tflite_path = deploy_dir / f"{model_name}.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print(f"✓ TensorFlow Lite model saved: {tflite_path}")

        # 2. Create inference script
        inference_script = deploy_dir / 'inference.py'
        inference_script.write_text("""import tensorflow as tf
import numpy as np
import cv2
import json
from pathlib import Path

class RiceClassifier:
    def __init__(self, model_path, labels_path):
        # Load TFLite model
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        # Get input/output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        # Load labels
        with open(labels_path, 'r') as f:
            self.labels = json.load(f)

    def preprocess(self, image):
        # Convert to RGB
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize and normalize
        image = cv2.resize(image, (224, 224))
        image = image.astype(np.float32) / 255.0

        return np.expand_dims(image, axis=0)

    def predict(self, image):
        # Preprocess
        input_data = self.preprocess(image)

        # Set input tensor
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)

        # Run inference
        self.interpreter.invoke()

        # Get output
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])

        # Get top predictions
        top_k = 5
        predictions = output_data[0]
        top_indices = np.argsort(predictions)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            label = self.labels.get(str(idx), f"Class_{idx}")
            confidence = float(predictions[idx])
            results.append({"label": label, "confidence": confidence})

        return results

if __name__ == "__main__":
    # Example usage
    classifier = RiceClassifier(
        model_path="mobilenetv4_rice.tflite",
        labels_path="labels.json"
    )

    # Load and predict on a sample image
    image = cv2.imread("sample_rice.jpg")
    if image is not None:
        predictions = classifier.predict(image)
        for pred in predictions:
            print(f"{pred['label']}: {pred['confidence']:.4f}")
""")
        print(f"✓ Inference script saved: {inference_script}")

        # 3. Create README
        readme_path = deploy_dir / 'README.md'
        readme_path.write_text(f"""# RiceNetBD - MobileNetV4 Rice Variety Classifier

## Model Details
- Model: MobileNetV4 optimized for rice variety classification
- Input size: 224x224 RGB
- Output: Classification of 127 BRRI rice varieties
- Model size: ~{Path(tflite_path).stat().st_size / (1024*1024):.1f} MB

## Files
- `{model_name}.tflite`: TensorFlow Lite model for mobile deployment
- `inference.py`: Python inference script
- `training_config.json`: Training configuration
- `labels.json`: Class labels

## Usage

### Python Inference
```python
from inference import RiceClassifier

classifier = RiceClassifier(
    model_path="{model_name}.tflite",
    labels_path="labels.json"
)

# Predict on an image
import cv2
image = cv2.imread("sample.jpg")
predictions = classifier.predict(image)
```

### Mobile Deployment
1. Add the `.tflite` file to your Android/iOS project
2. Use TensorFlow Lite runtime for inference
3. Preprocess images to 224x224 RGB

## Performance
- Accuracy: See training_info.json for detailed metrics
- Inference time: < 100ms on modern smartphones
- Memory usage: < 50MB

## Dataset
Trained on the RiceBDNet dataset with 127 BRRI rice varieties.

## License
Use for academic and research purposes with proper attribution.
""")
        print(f"✓ README saved: {readme_path}")

        # 4. Copy training info
        import shutil
        info_src = model_dir / f"{model_name}_info.json"
        config_src = model_dir / 'training_config.json'

        for src in [info_src, config_src]:
            if src.exists():
                shutil.copy2(src, deploy_dir / src.name)
                print(f"✓ Copied: {src.name}")

        print(f"\n✓ Deployment package created at: {deploy_dir}")

    except Exception as e:
        print(f"Deployment package creation failed: {e}")


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description='RiceNetBD - MobileNetV4 Rice Variety Classification System'
    )

    parser.add_argument(
        '--mode', type=str, required=True,
        choices=['all', 'preprocess', 'train', 'test', 'deploy'],
        help='Execution mode')
    parser.add_argument(
        '--data_dir', type=str, default='./dataset',
        help='Directory with raw dataset (for preprocessing)')
    parser.add_argument(
        '--preprocessed_dir', type=str, default='./data/preprocessed',
        help='Directory for preprocessed data')
    parser.add_argument(
        '--output_dir', type=str, default='./models',
        help='Directory to save models')
    parser.add_argument(
        '--model_name', type=str, default=None,
        help='Name for the trained model (default: <backbone>_rice)')
    parser.add_argument(
        '--epochs', type=int, default=100,
        help='Number of training epochs')
    parser.add_argument(
        '--batch_size', type=int, default=32,
        help='Batch size for training')
    parser.add_argument(
        '--learning_rate', type=float, default=0.0003,
        help='Peak learning rate (after warmup)')
    parser.add_argument(
        '--width_multiplier', type=float, default=1.0,
        help='Width multiplier for model architecture (mobilenetv4 only)')
    parser.add_argument(
        '--backbone', type=str, default='mobilenetv4',
        choices=['mobilenetv4', 'mobilenetv3', 'timm_mobilenetv4'],
        help='mobilenetv4 (custom Keras, from scratch), mobilenetv3 (Keras, '
             'ImageNet-pretrained) or timm_mobilenetv4 (official MobileNetV4, '
             'ImageNet-pretrained, PyTorch)')
    parser.add_argument(
        '--timm_model', type=str,
        default='mobilenetv4_hybrid_medium.e500_r224_in1k',
        help='timm model name (timm_mobilenetv4 only)')
    parser.add_argument(
        '--no_mixed_precision', action='store_true',
        help='Disable mixed precision training')

    args = parser.parse_args()
    if args.model_name is None:
        args.model_name = f'{args.backbone}_rice'

    print("="*60)
    print("RICENETBD - MOBILENETV4 RICE VARIETY CLASSIFICATION")
    print("="*60)
    print("System developed for automated BRRI rice variety identification")
    print("Based on the research paper: RiceBDNet: A Large-Scale Rice")
    print("Image Dataset and Real-Time Deep Learning-Based Framework")
    print("="*60)

    # Check dependencies first
    check_dependencies()

    # Training configuration
    config = {
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'width_multiplier': args.width_multiplier,
        'backbone': args.backbone,
        'timm_model': args.timm_model if args.backbone == 'timm_mobilenetv4' else None,
        'use_mixed_precision': not args.no_mixed_precision
    }

    # Execute based on mode
    if args.mode == 'all':
        # Full pipeline
        print("\nRunning complete pipeline...")

        # 1. Preprocess
        if not run_preprocessing(args.data_dir, args.preprocessed_dir):
            print("Preprocessing failed. Exiting.")
            return

        # 2. Train
        if not run_training(args.preprocessed_dir, args.output_dir, args.model_name, config):
            print("Training failed. Exiting.")
            return

        # 3. Create deployment package
        create_deployment_package(args.output_dir, args.model_name)

        print("\n" + "="*60)
        print("✓ COMPLETE PIPELINE FINISHED")
        print("="*60)

    elif args.mode == 'preprocess':
        run_preprocessing(args.data_dir, args.preprocessed_dir)

    elif args.mode == 'train':
        run_training(args.preprocessed_dir, args.output_dir, args.model_name, config)

    elif args.mode == 'test':
        model_path = Path(args.output_dir) / args.model_name / f"{args.model_name}_final.keras"
        test_inference(str(model_path), args.data_dir)

    elif args.mode == 'deploy':
        create_deployment_package(args.output_dir, args.model_name)

    print("\nDone!")


if __name__ == "__main__":
    main()
