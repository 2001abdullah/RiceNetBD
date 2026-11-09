"""
Test script to verify MobileNetV4 model and preprocessing work correctly
"""

import sys

# Windows consoles default to cp1252, which cannot print ✓/✗
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import traceback


def test_imports():
    """Test that all required packages can be imported"""
    print("Testing imports...")
    try:
        import tensorflow as tf
        print(f"✓ TensorFlow {tf.__version__}")
    except ImportError as e:
        print(f"✗ TensorFlow import failed: {e}")
        return False

    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False

    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False

    try:
        import sklearn  # noqa: F401
        print("✓ scikit-learn")
    except ImportError as e:
        print(f"✗ scikit-learn import failed: {e}")
        return False

    try:
        import matplotlib  # noqa: F401
        print("✓ Matplotlib")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False

    try:
        import tqdm  # noqa: F401
        print("✓ tqdm")
    except ImportError as e:
        print(f"✗ tqdm import failed: {e}")
        return False

    print("\n✓ All imports successful!\n")
    return True


def test_model_creation():
    """Test MobileNetV4 model creation"""
    print("Testing MobileNetV4 model creation...")
    try:
        from mobilenetv4 import create_mobilenetv4_model

        # Create model with default parameters
        model = create_mobilenetv4_model(
            num_classes=10,  # Test with 10 classes
            input_shape=(224, 224, 3),
            width_multiplier=1.0,
            dropout_rate=0.2
        )

        print("✓ Model created successfully")

        # Test model build
        import tensorflow as tf
        model.build((None, 224, 224, 3))
        print("✓ Model built successfully")

        # Test forward pass
        dummy_input = tf.random.normal((1, 224, 224, 3))
        output = model(dummy_input, training=False)
        print(f"✓ Forward pass successful, output shape: {output.shape}")

        # Count parameters
        total_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
        print(f"✓ Total trainable parameters: {total_params:,}")

        return True

    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        traceback.print_exc()
        return False


def test_preprocessing():
    """Test preprocessing functions"""
    print("\nTesting preprocessing functions...")
    try:
        import cv2
        import numpy as np
        from preprocess import RiceImagePreprocessor

        # Create a dummy image
        dummy_image = np.random.randint(0, 255, (500, 500, 3), dtype=np.uint8)

        # Save dummy image temporarily
        import tempfile
        import os
        with tempfile.TemporaryDirectory() as tmpdir:
            test_img_path = os.path.join(tmpdir, "test.jpg")
            cv2.imwrite(test_img_path, dummy_image)

            # Create preprocessor
            preprocessor = RiceImagePreprocessor(
                input_dir=tmpdir,
                output_dir=os.path.join(tmpdir, "output"),
                target_size=(224, 224)
            )

            # Test background removal
            processed = preprocessor.segment_grain_adaptive(test_img_path)
            if processed is not None:
                print(f"✓ Adaptive segmentation successful, shape: {processed.shape}")
            else:
                print("✗ Segmentation returned None")
                return False

            # Test resize and normalize
            normalized = preprocessor.resize_normalize(processed)
            if normalized is not None and normalized.shape == (224, 224, 3):
                print(f"✓ Resize and normalize successful, shape: {normalized.shape}")
            else:
                shape = normalized.shape if normalized is not None else None
                print(f"✗ Resize/normalize failed, shape: {shape}")
                return False

        print("✓ All preprocessing tests passed")
        return True

    except Exception as e:
        print(f"✗ Preprocessing test failed: {e}")
        traceback.print_exc()
        return False


def test_training_components():
    """Test training pipeline components"""
    print("\nTesting training components...")
    try:
        import tensorflow as tf
        import keras

        # Test optimizer creation
        _ = keras.optimizers.AdamW(learning_rate=0.001, weight_decay=1e-5)
        print("✓ Optimizer created successfully")

        # Test loss function
        _ = keras.losses.SparseCategoricalCrossentropy(from_logits=False)
        print("✓ Loss function created successfully")

        # Test data augmentation
        img = tf.random.normal((224, 224, 3))
        augmented = tf.image.random_flip_left_right(img)
        augmented = tf.image.random_brightness(augmented, 0.2)
        print("✓ Data augmentation functions work")

        return True

    except Exception as e:
        print(f"✗ Training components test failed: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("="*60)
    print("RICENETBD MODEL VERIFICATION TEST")
    print("="*60)
    print()

    results = []

    # Test 1: Imports
    results.append(("Imports", test_imports()))

    if results[0][1]:  # Only continue if imports succeeded
        # Test 2: Model creation
        results.append(("Model Creation", test_model_creation()))

        # Test 3: Preprocessing
        results.append(("Preprocessing", test_preprocessing()))

        # Test 4: Training components
        results.append(("Training Components", test_training_components()))

    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name}: {status}")

    all_passed = all(passed for _, passed in results)
    print("\n" + "="*60)
    if all_passed:
        print("✓ ALL TESTS PASSED - System is ready for training!")
    else:
        print("✗ SOME TESTS FAILED - Please fix issues before training")
    print("="*60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
