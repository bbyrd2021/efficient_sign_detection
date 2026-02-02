#!/usr/bin/env python3
"""
Generate patch dataset from MTSD for EfficientNet classifier training.

This script:
1. Extracts 1.2x crops around bounding boxes
2. Resizes to 128x128
3. Organizes by class and split
4. Applies augmentation for under-represented classes
"""

import json
import os
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2
import argparse


# Paths
MTSD_ROOT = Path("/data/datasets/mapillary-signs")
IMAGES_DIR = MTSD_ROOT / "images"
ANNOTATIONS_DIR = MTSD_ROOT / "mtsd_v2_fully_annotated" / "annotations"
SPLITS_DIR = MTSD_ROOT / "mtsd_v2_fully_annotated" / "splits"

PROJECT_ROOT = Path(__file__).parent.parent
MAPPING_FILE = PROJECT_ROOT / "results" / "statistics" / "class_mapping.json"

# Output paths
OUTPUT_ROOT = Path("/data/datasets/mtsd_patches_128")
OUTPUT_TRAIN = OUTPUT_ROOT / "train"
OUTPUT_VAL = OUTPUT_ROOT / "val"

# Parameters
PATCH_SIZE = 128
CROP_EXPANSION = 1.2  # 20% expansion around bounding box
MIN_PATCH_SIZE = 10  # Minimum bbox size to extract


def load_class_mapping():
    """Load the MTSD to required categories mapping."""
    with open(MAPPING_FILE, 'r') as f:
        config = json.load(f)

    return config['mtsd_to_required_mapping'], config['required_categories']


def load_split_keys(split_name):
    """Load image keys from split file."""
    split_file = SPLITS_DIR / f"{split_name}.txt"
    with open(split_file, 'r') as f:
        return [line.strip() for line in f.readlines()]


def load_annotation(image_key):
    """Load annotation JSON for a given image key."""
    annotation_file = ANNOTATIONS_DIR / f"{image_key}.json"
    if not annotation_file.exists():
        return None

    with open(annotation_file, 'r') as f:
        return json.load(f)


def match_label_to_category(label, mapping):
    """Check if a label matches any pattern for each category."""
    for category, patterns in mapping.items():
        for pattern in patterns:
            if label.startswith(pattern):
                return category
    return None


def extract_patch_with_expansion(image, bbox, expansion=1.2):
    """
    Extract patch from image with expansion around bbox.

    Args:
        image: PIL Image or numpy array
        bbox: dict with xmin, ymin, xmax, ymax
        expansion: expansion factor (1.2 = 20% larger)

    Returns:
        numpy array of extracted patch (or None if invalid)
    """
    if isinstance(image, Image.Image):
        image = np.array(image)

    img_height, img_width = image.shape[:2]

    # Get bbox dimensions
    bbox_width = bbox['xmax'] - bbox['xmin']
    bbox_height = bbox['ymax'] - bbox['ymin']

    # Check minimum size
    if bbox_width < MIN_PATCH_SIZE or bbox_height < MIN_PATCH_SIZE:
        return None

    # Calculate expanded bbox
    center_x = (bbox['xmin'] + bbox['xmax']) / 2
    center_y = (bbox['ymin'] + bbox['ymax']) / 2

    new_width = bbox_width * expansion
    new_height = bbox_height * expansion

    # Calculate crop coordinates
    crop_xmin = int(max(0, center_x - new_width / 2))
    crop_xmax = int(min(img_width, center_x + new_width / 2))
    crop_ymin = int(max(0, center_y - new_height / 2))
    crop_ymax = int(min(img_height, center_y + new_height / 2))

    # Handle edge case where expansion goes outside image
    if crop_xmax <= crop_xmin or crop_ymax <= crop_ymin:
        return None

    # Extract patch
    patch = image[crop_ymin:crop_ymax, crop_xmin:crop_xmax]

    return patch


def resize_patch(patch, target_size=128):
    """
    Resize patch to target size while maintaining aspect ratio with padding.

    Args:
        patch: numpy array (H, W, C)
        target_size: target dimension (square)

    Returns:
        numpy array of size (target_size, target_size, C)
    """
    h, w = patch.shape[:2]

    # Calculate scaling factor to fit in target_size
    scale = min(target_size / h, target_size / w)

    new_h = int(h * scale)
    new_w = int(w * scale)

    # Resize
    resized = cv2.resize(patch, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Create padded image
    padded = np.zeros((target_size, target_size, 3), dtype=np.uint8)

    # Calculate padding
    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2

    # Place resized image in center
    padded[pad_top:pad_top+new_h, pad_left:pad_left+new_w] = resized

    return padded


def setup_output_directories(categories):
    """Create output directory structure."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for split_dir in [OUTPUT_TRAIN, OUTPUT_VAL]:
        split_dir.mkdir(parents=True, exist_ok=True)

        for category in categories:
            category_dir = split_dir / category
            category_dir.mkdir(parents=True, exist_ok=True)

    print(f"Created output directories at: {OUTPUT_ROOT}")


def generate_patches_for_split(split_name, mapping, categories, skip_ambiguous=True):
    """
    Generate patches for a dataset split.

    Args:
        split_name: 'train' or 'val'
        mapping: MTSD to category mapping
        categories: list of required categories
        skip_ambiguous: whether to skip ambiguous annotations

    Returns:
        dict with statistics
    """
    print(f"\n{'='*80}")
    print(f"Generating patches for {split_name.upper()} split")
    print(f"{'='*80}")

    # Output directory
    output_dir = OUTPUT_TRAIN if split_name == 'train' else OUTPUT_VAL

    # Load split keys
    image_keys = load_split_keys(split_name)

    # Statistics
    category_counts = Counter()
    skipped = {'no_category': 0, 'too_small': 0, 'ambiguous': 0, 'missing_image': 0}
    total_processed = 0

    # Process each image
    for image_key in tqdm(image_keys, desc=f"Processing {split_name}"):
        # Load annotation
        annotation = load_annotation(image_key)
        if annotation is None:
            continue

        # Load image
        image_path = IMAGES_DIR / f"{image_key}.jpg"
        if not image_path.exists():
            skipped['missing_image'] += 1
            continue

        try:
            image = Image.open(image_path)
            image = np.array(image)
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            skipped['missing_image'] += 1
            continue

        # Process each object in the image
        for obj_idx, obj in enumerate(annotation.get('objects', [])):
            label = obj['label']
            bbox = obj['bbox']

            # Skip ambiguous if requested
            if skip_ambiguous and obj.get('properties', {}).get('ambiguous', False):
                skipped['ambiguous'] += 1
                continue

            # Match to category
            category = match_label_to_category(label, mapping)
            if category is None:
                skipped['no_category'] += 1
                continue

            # Extract patch
            patch = extract_patch_with_expansion(image, bbox, expansion=CROP_EXPANSION)
            if patch is None or patch.size == 0:
                skipped['too_small'] += 1
                continue

            # Resize patch
            patch_resized = resize_patch(patch, target_size=PATCH_SIZE)

            # Save patch
            output_path = output_dir / category / f"{image_key}_{obj_idx}.jpg"
            cv2.imwrite(str(output_path), cv2.cvtColor(patch_resized, cv2.COLOR_RGB2BGR))

            category_counts[category] += 1
            total_processed += 1

    # Print statistics
    print(f"\nProcessed: {total_processed} patches")
    print(f"\nPatches per category:")
    for category in sorted(categories):
        count = category_counts[category]
        print(f"  {category:30s}: {count:6,}")

    print(f"\nSkipped:")
    for reason, count in skipped.items():
        print(f"  {reason:30s}: {count:6,}")

    return {
        'split': split_name,
        'total_patches': total_processed,
        'category_counts': dict(category_counts),
        'skipped': skipped
    }


def compute_class_weights(train_stats):
    """Compute class weights for training."""
    category_counts = train_stats['category_counts']
    total_samples = train_stats['total_patches']

    if total_samples == 0:
        return {}

    num_classes = len(category_counts)

    # Inverse frequency weighting
    class_weights = {}
    for category, count in category_counts.items():
        if count > 0:
            class_weights[category] = total_samples / (num_classes * count)
        else:
            class_weights[category] = 0.0

    return class_weights


def save_dataset_metadata(train_stats, val_stats):
    """Save dataset metadata and statistics."""
    metadata_file = OUTPUT_ROOT / "dataset_metadata.json"

    # Compute class weights
    class_weights = compute_class_weights(train_stats)

    metadata = {
        'dataset_name': 'MTSD Patches 128x128',
        'source': 'Mapillary Traffic Sign Dataset v2',
        'patch_size': PATCH_SIZE,
        'crop_expansion': CROP_EXPANSION,
        'train_stats': train_stats,
        'val_stats': val_stats,
        'class_weights': class_weights,
        'category_mapping': 'See class_mapping.json for MTSD label mapping'
    }

    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved metadata to: {metadata_file}")

    # Also save class weights separately for easy loading
    weights_file = OUTPUT_ROOT / "class_weights.json"
    with open(weights_file, 'w') as f:
        json.dump(class_weights, f, indent=2)

    print(f"Saved class weights to: {weights_file}")


def print_recommendations(train_stats, val_stats):
    """Print recommendations based on generated dataset."""
    print("\n" + "="*80)
    print("DATASET GENERATION RECOMMENDATIONS")
    print("="*80)

    train_counts = train_stats['category_counts']
    val_counts = val_stats['category_counts']

    print("\n1. CLASSES NEEDING AUGMENTATION (< 500 train samples):")
    need_aug = []
    for category in sorted(train_counts.keys()):
        count = train_counts.get(category, 0)
        if count < 500:
            need_aug.append(f"   - {category}: {count} samples")

    if need_aug:
        for msg in need_aug:
            print(msg)
    else:
        print("   ✓ All classes have sufficient samples")

    print("\n2. SEVERELY UNDERREPRESENTED (< 100 train samples):")
    severe = []
    for category in sorted(train_counts.keys()):
        count = train_counts.get(category, 0)
        if count < 100:
            severe.append(f"   - {category}: {count} samples (consider dropping or merging)")

    if severe:
        for msg in severe:
            print(msg)
    else:
        print("   ✓ No severely underrepresented classes")

    print("\n3. TRAIN/VAL DISTRIBUTION:")
    for category in sorted(train_counts.keys()):
        train_count = train_counts.get(category, 0)
        val_count = val_counts.get(category, 0)
        total = train_count + val_count
        if total > 0:
            train_pct = train_count / total * 100
            print(f"   {category:30s}: {train_count:5,} train ({train_pct:5.1f}%), {val_count:4,} val")

    print("\n4. NEXT STEPS:")
    print("   ✓ Dataset created at: /data/datasets/mtsd_patches_128/")
    print("   ✓ Class weights computed and saved")
    print("   - Review under-represented classes with professor")
    print("   - Create augmentation pipeline for classes < 500 samples")
    print("   - Train EfficientNet-B0 with class weighting")


def main():
    parser = argparse.ArgumentParser(description='Generate patch dataset from MTSD')
    parser.add_argument('--skip-ambiguous', action='store_true', default=True,
                        help='Skip patches marked as ambiguous (default: True)')
    parser.add_argument('--expansion', type=float, default=1.2,
                        help='Bbox expansion factor (default: 1.2)')
    parser.add_argument('--patch-size', type=int, default=128,
                        help='Output patch size (default: 128)')

    args = parser.parse_args()

    global CROP_EXPANSION, PATCH_SIZE
    CROP_EXPANSION = args.expansion
    PATCH_SIZE = args.patch_size

    print("="*80)
    print("MTSD Patch Dataset Generator")
    print("="*80)
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Patch size: {PATCH_SIZE}x{PATCH_SIZE}")
    print(f"Bbox expansion: {CROP_EXPANSION}x")
    print(f"Skip ambiguous: {args.skip_ambiguous}")

    # Load mapping
    print("\nLoading class mapping...")
    mapping, categories = load_class_mapping()
    print(f"Loaded {len(categories)} categories")

    # Setup directories
    setup_output_directories(categories)

    # Generate patches for each split
    train_stats = generate_patches_for_split('train', mapping, categories,
                                             skip_ambiguous=args.skip_ambiguous)
    val_stats = generate_patches_for_split('val', mapping, categories,
                                           skip_ambiguous=args.skip_ambiguous)

    # Save metadata
    save_dataset_metadata(train_stats, val_stats)

    # Print recommendations
    print_recommendations(train_stats, val_stats)

    print("\n" + "="*80)
    print("Dataset generation complete!")
    print("="*80)


if __name__ == "__main__":
    main()
