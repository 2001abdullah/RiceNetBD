"""
Data Preprocessing for Rice Variety Classification
- Load images
- Segment grain (remove background, make it black)
- Normalize and augment
- Save preprocessed dataset
"""

import cv2
import numpy as np
from pathlib import Path
import json
import csv
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import argparse


def load_dataset_info(data_dir):
    """
    Load a preprocessed dataset: the variety summary from dataset_info.json
    plus the per-image rows of dataset_manifest.csv grouped into
    'train' / 'val' / 'test' lists of {'path', 'variety', 'variety_id'}.
    """
    data_dir = Path(data_dir)

    with open(data_dir / 'dataset_info.json', 'r') as f:
        dataset_info = json.load(f)

    for split in ('train', 'val', 'test'):
        dataset_info[split] = []
    with open(data_dir / 'dataset_manifest.csv', 'r', newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            dataset_info[row['split']].append({
                'path': row['path'],
                'variety': row['variety'],
                'variety_id': int(row['variety_id'])
            })

    return dataset_info


class RiceImagePreprocessor:
    def __init__(self, input_dir, output_dir, target_size=(224, 224)):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.target_size = target_size
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def remove_background_black(self, image_path):
        """
        Remove background from rice grain image and make it black.
        Uses HSV-based segmentation to isolate the grain.
        """
        img = cv2.imread(str(image_path))
        if img is None:
            return None

        # Convert to HSV for better segmentation
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Create mask: detect grain (typically lighter than background)
        # Adjust these ranges based on your dataset
        lower_bound = np.array([0, 0, 50])      # Lower hue, sat, value
        upper_bound = np.array([180, 255, 255])  # Upper bounds

        mask = cv2.inRange(hsv, lower_bound, upper_bound)

        # Morphological operations to clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # Apply Gaussian blur to mask edges
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        # Create output image with black background
        result = img.copy()
        result[mask == 0] = [0, 0, 0]  # Set background to black

        return result

    def segment_grain_adaptive(self, image_path, work_size=512):
        """
        Isolate a single bright grain on a dark, textured background.
        Robust to uneven lighting/glare: a top-hat filter removes the
        slowly varying background brightness before thresholding, and
        only the largest blob (the grain) is kept.
        """
        img = cv2.imread(str(image_path))
        if img is None:
            return None

        # Build the mask on a downscaled copy (fast, and kernel sizes
        # stay relative to the image)
        h, w = img.shape[:2]
        scale = work_size / max(h, w)
        small = cv2.resize(img, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)
        l_channel = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0]
        l_channel = cv2.GaussianBlur(l_channel, (0, 0), 2)  # suppress mat texture

        # Top-hat: keeps bright objects narrower than the kernel (the grain),
        # drops large bright areas (glare, lighting gradients)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (work_size // 6, work_size // 6))
        tophat = cv2.morphologyEx(l_channel, cv2.MORPH_TOPHAT, kernel)
        _, mask = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Opening cuts thin bridges between the grain and texture speckles
        open_size = work_size // 50
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size)))

        # Keep only the largest connected component (the grain)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if num_labels < 2:
            return None
        grain_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == grain_label, 255, 0).astype(np.uint8)

        # Fill holes inside the grain outline
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, contours, -1, 255, thickness=-1)

        # Back to full resolution and black out the background
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        result = img.copy()
        result[mask < 128] = [0, 0, 0]

        return result

    def resize_normalize(self, image):
        """Resize and normalize image to model input size."""
        if image is None:
            return None

        h, w = image.shape[:2]

        # Resize maintaining aspect ratio
        if h > w:
            new_h = self.target_size[0]
            new_w = int(self.target_size[1] * w / h)
        else:
            new_w = self.target_size[1]
            new_h = int(self.target_size[0] * h / w)

        image = cv2.resize(image, (new_w, new_h))

        # Create canvas with black background
        canvas = np.zeros((self.target_size[0], self.target_size[1], 3), dtype=np.uint8)
        y_offset = (self.target_size[0] - new_h) // 2
        x_offset = (self.target_size[1] - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = image

        return canvas

    def process_dataset(self, method='adaptive', split_ratio=0.2, test_ratio=0.1):
        """
        Process all images in the dataset.
        Organize into train/val/test splits.

        Expected directory structure:
        input_dir/
            BR64/
                image1.jpg
                image2.jpg
            BR65/
                ...
        """
        variety_dirs = [d for d in self.input_dir.iterdir() if d.is_dir()]

        if not variety_dirs:
            print(f"No subdirectories found in {self.input_dir}")
            return None

        dataset_info = {'varieties': {}}

        # Per-image manifest is streamed to CSV so a crash mid-run keeps
        # every row written so far
        manifest_path = self.output_dir / 'dataset_manifest.csv'
        with open(manifest_path, 'w', newline='', encoding='utf-8') as manifest_file:
            manifest = csv.writer(manifest_file)
            manifest.writerow(['path', 'variety', 'variety_id', 'split'])
            self._process_varieties(variety_dirs, method, split_ratio,
                                    test_ratio, dataset_info, manifest)

        # Save per-variety summary
        info_path = self.output_dir / 'dataset_info.json'
        with open(info_path, 'w') as f:
            json.dump(dataset_info, f, indent=2)

        print("\nDataset preprocessing complete!")
        print(f"Output directory: {self.output_dir}")
        print(f"Image manifest saved to: {manifest_path}")
        print(f"Dataset info saved to: {info_path}")

        return dataset_info

    def _process_varieties(self, variety_dirs, method, split_ratio, test_ratio,
                           dataset_info, manifest):
        for variety_idx, variety_dir in enumerate(sorted(variety_dirs)):
            variety_name = variety_dir.name
            print(f"\nProcessing {variety_name}...")

            variety_output = self.output_dir / variety_name
            variety_output.mkdir(exist_ok=True)

            # Create split subdirectories
            for split in ['train', 'val', 'test']:
                (variety_output / split).mkdir(exist_ok=True)

            # Get all image files
            image_files = (list(variety_dir.glob('*.jpg')) +
                           list(variety_dir.glob('*.png')) +
                           list(variety_dir.glob('*.jpeg')))

            if not image_files:
                print(f"  No images found in {variety_dir}")
                continue

            print(f"  Found {len(image_files)} images")

            # Split dataset
            train_val, test_split = train_test_split(
                image_files, test_size=test_ratio, random_state=42
            )
            train_split, val_split = train_test_split(
                train_val, test_size=split_ratio/(1-test_ratio), random_state=42
            )

            dataset_info['varieties'][variety_name] = {
                'id': variety_idx,
                'count': len(image_files),
                'train': len(train_split),
                'val': len(val_split),
                'test': len(test_split)
            }

            # Process each split
            for split_name, split_files in [('train', train_split),
                                            ('val', val_split),
                                            ('test', test_split)]:
                for img_file in tqdm(split_files, desc=f"{variety_name} - {split_name}"):
                    try:
                        # Choose segmentation method
                        if method == 'adaptive':
                            processed = self.segment_grain_adaptive(img_file)
                        else:
                            processed = self.remove_background_black(img_file)

                        # Normalize
                        processed = self.resize_normalize(processed)

                        if processed is not None:
                            # Save processed image
                            output_path = (variety_output / split_name /
                                           f"{img_file.stem}_processed.jpg")
                            cv2.imwrite(str(output_path), processed)

                            # Record in manifest
                            manifest.writerow([
                                output_path.relative_to(self.output_dir).as_posix(),
                                variety_name,
                                variety_idx,
                                split_name
                            ])
                    except Exception as e:
                        print(f"  Error processing {img_file.name}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess rice images')
    parser.add_argument(
        '--input', type=str, required=True,
        help='Input directory with rice images')
    parser.add_argument(
        '--output', type=str, default='./data/preprocessed',
        help='Output directory')
    parser.add_argument(
        '--method', type=str, default='adaptive',
        choices=['adaptive', 'hsv'],
        help='Segmentation method')
    parser.add_argument('--size', type=int, default=224, help='Target image size')

    args = parser.parse_args()

    preprocessor = RiceImagePreprocessor(
        args.input,
        args.output,
        target_size=(args.size, args.size)
    )

    dataset_info = preprocessor.process_dataset(method=args.method)
