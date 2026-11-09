"""
Convert a trained timm MobileNetV4 (ONNX written by train_timm.py) to
TensorFlow Lite and check the converted models on the test set.

Run with the converter environment, not the training one:
    .venv_tflite\\Scripts\\python.exe export_tflite_timm.py --model_dir models/timm_mobilenetv4_rice

Outputs (next to the ONNX file):
    <name>.tflite          float32, matches PyTorch exactly
    <name>_float16.tflite  float16 weights, for mobile GPU delegates
    <name>_int8.tflite     int8 weights (dynamic range), ~4x smaller

All take NHWC RGB input in [0, 1] (1x224x224x3) and output probabilities,
the same interface as the Keras TFLite models.
"""

import sys
import shutil
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from preprocess import load_dataset_info

# Windows consoles default to cp1252, which cannot print ✓/✗
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def convert(onnx_path, out_dir):
    """ONNX -> float32 + float16 TFLite (onnx2tf), then int8 weights (ai-edge-quantizer)"""
    from ai_edge_quantizer import quantizer, recipe

    name = onnx_path.stem
    with tempfile.TemporaryDirectory() as tmp:
        # Default flatbuffer_direct backend: the tf_converter backend
        # mis-converts the Mobile MQA attention blocks
        subprocess.run([sys.executable, '-m', 'onnx2tf', '-i', str(onnx_path),
                        '-o', tmp, '-n'], check=True)
        float32_path = out_dir / f'{name}.tflite'
        shutil.copy(Path(tmp) / f'{name}_float32.tflite', float32_path)
        shutil.copy(Path(tmp) / f'{name}_float16.tflite', out_dir / f'{name}_float16.tflite')

    # onnx2tf's own quantization produces NaNs for MobileNetV4; quantize the
    # float32 model with ai-edge-quantizer instead
    int8_path = out_dir / f'{name}_int8.tflite'
    qt = quantizer.Quantizer(str(float32_path))
    qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    qt.quantize().export_model(str(int8_path), overwrite=True)

    return float32_path, int8_path


def evaluate(tflite_path, test_data, data_dir):
    """Top-1 accuracy of a TFLite model on the preprocessed test images"""
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]['index']
    output_index = interpreter.get_output_details()[0]['index']

    correct = 0
    for item in test_data:
        img = cv2.imread(str(Path(data_dir) / item['path']))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224)).astype(np.float32) / 255.0
        interpreter.set_tensor(input_index, img[None])
        interpreter.invoke()
        correct += int(interpreter.get_tensor(output_index)[0].argmax() == item['variety_id'])
    return correct / len(test_data)


def main():
    parser = argparse.ArgumentParser(description='Export timm MobileNetV4 to TensorFlow Lite')
    parser.add_argument(
        '--model_dir', type=str, default='./models/timm_mobilenetv4_rice',
        help='Folder with the .onnx written by train_timm.py')
    parser.add_argument(
        '--model_name', type=str, default=None,
        help='Model name (default: folder name)')
    parser.add_argument(
        '--data_dir', type=str, default='./data/preprocessed',
        help='Preprocessed data, used to check accuracy of the converted models')
    parser.add_argument(
        '--skip_eval', action='store_true',
        help='Skip the test-set accuracy check')
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    model_name = args.model_name or model_dir.name
    onnx_path = model_dir / f'{model_name}.onnx'
    if not onnx_path.exists():
        print(f"✗ ONNX model not found: {onnx_path}")
        return 1

    print(f"Converting {onnx_path} ...")
    float32_path, int8_path = convert(onnx_path, model_dir)
    for path in [float32_path, model_dir / f'{model_name}_float16.tflite', int8_path]:
        print(f"✓ {path.name}: {path.stat().st_size / 1e6:.1f} MB")

    if not args.skip_eval:
        test_data = load_dataset_info(args.data_dir)['test']
        print(f"\nChecking accuracy on {len(test_data)} test images...")
        for path in [float32_path, int8_path]:
            print(f"  {path.name}: {evaluate(path, test_data, args.data_dir):.4f}")
        print("(float16 runs on mobile GPU delegates and is not checked on the desktop)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
