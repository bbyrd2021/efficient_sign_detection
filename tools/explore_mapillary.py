#!/usr/bin/env python3
"""
Mapillary Traffic Sign Dataset Explorer
This script analyzes the MTSD dataset to understand:
- Class distribution
- Bounding box statistics
- Train/val/test splits
- Data quality issues
"""

import json
import os
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Dataset paths
DATASET_ROOT = Path("/data/datasets/mapillary-signs")
IMAGES_DIR = DATASET_ROOT / "images"
ANNOTATIONS_DIR = DATASET_ROOT / "mtsd_v2_fully_annotated" / "annotations"
SPLITS_DIR = DATASET_ROOT / "mtsd_v2_fully_annotated" / "splits"

# Output directories (relative to project root)
PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
VIZ_DIR = RESULTS_DIR / "visualizations"
STATS_DIR = RESULTS_DIR / "statistics"


def setup_output_directories():
    """Create output directories if they don't exist."""
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directories created:")
    print(f"  - Visualizations: {VIZ_DIR}")
    print(f"  - Statistics: {STATS_DIR}")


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


def analyze_split(split_name):
    """Analyze a dataset split."""
    print(f"\n{'='*60}")
    print(f"Analyzing {split_name.upper()} split")
    print(f"{'='*60}")

    image_keys = load_split_keys(split_name)
    print(f"Total images: {len(image_keys)}")

    # Statistics collectors
    class_counts = Counter()
    bbox_widths = []
    bbox_heights = []
    bbox_areas = []
    objects_per_image = []
    empty_images = 0
    missing_annotations = 0
    panoramas = 0

    # Property statistics
    property_counts = defaultdict(int)

    for image_key in tqdm(image_keys, desc=f"Processing {split_name}"):
        annotation = load_annotation(image_key)

        if annotation is None:
            missing_annotations += 1
            continue

        if annotation.get('ispano', False):
            panoramas += 1

        objects = annotation.get('objects', [])
        objects_per_image.append(len(objects))

        if len(objects) == 0:
            empty_images += 1

        for obj in objects:
            # Class statistics
            label = obj['label']
            class_counts[label] += 1

            # Bounding box statistics
            bbox = obj['bbox']
            width = bbox['xmax'] - bbox['xmin']
            height = bbox['ymax'] - bbox['ymin']
            area = width * height

            bbox_widths.append(width)
            bbox_heights.append(height)
            bbox_areas.append(area)

            # Property statistics
            properties = obj.get('properties', {})
            for prop, value in properties.items():
                if value:
                    property_counts[prop] += 1

    # Print statistics
    print(f"\n--- Image Statistics ---")
    print(f"Missing annotations: {missing_annotations}")
    print(f"Empty images (no objects): {empty_images}")
    print(f"Panoramas: {panoramas}")
    print(f"Images with objects: {len(image_keys) - empty_images}")

    print(f"\n--- Object Statistics ---")
    print(f"Total objects: {sum(class_counts.values())}")
    print(f"Unique classes: {len(class_counts)}")
    print(f"Objects per image - Mean: {np.mean(objects_per_image):.2f}, "
          f"Median: {np.median(objects_per_image):.2f}, "
          f"Max: {max(objects_per_image) if objects_per_image else 0}")

    print(f"\n--- Bounding Box Statistics ---")
    if bbox_widths:
        print(f"Width  - Mean: {np.mean(bbox_widths):.1f}, Median: {np.median(bbox_widths):.1f}, "
              f"Min: {np.min(bbox_widths):.1f}, Max: {np.max(bbox_widths):.1f}")
        print(f"Height - Mean: {np.mean(bbox_heights):.1f}, Median: {np.median(bbox_heights):.1f}, "
              f"Min: {np.min(bbox_heights):.1f}, Max: {np.max(bbox_heights):.1f}")
        print(f"Area   - Mean: {np.mean(bbox_areas):.1f}, Median: {np.median(bbox_areas):.1f}")

    print(f"\n--- Top 20 Classes ---")
    for i, (label, count) in enumerate(class_counts.most_common(20), 1):
        print(f"{i:2d}. {label:50s} : {count:6d} ({count/sum(class_counts.values())*100:5.2f}%)")

    print(f"\n--- Property Statistics ---")
    for prop, count in sorted(property_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"{prop:30s}: {count:6d}")

    return {
        'split_name': split_name,
        'image_keys': image_keys,
        'class_counts': class_counts,
        'bbox_widths': bbox_widths,
        'bbox_heights': bbox_heights,
        'bbox_areas': bbox_areas,
        'objects_per_image': objects_per_image,
        'property_counts': property_counts
    }


def plot_statistics(split_stats_list):
    """Create visualization plots for the dataset."""
    print("\n" + "="*60)
    print("Creating visualization plots...")
    print("="*60)

    fig = plt.figure(figsize=(20, 12))

    # Plot 1: Class distribution comparison
    ax1 = plt.subplot(3, 3, 1)
    for stats in split_stats_list:
        top_classes = stats['class_counts'].most_common(15)
        classes = [c[0][:30] for c in top_classes]  # Truncate long names
        counts = [c[1] for c in top_classes]
        ax1.barh(range(len(classes)), counts, alpha=0.6, label=stats['split_name'])
    ax1.set_yticks(range(len(classes)))
    ax1.set_yticklabels(classes, fontsize=8)
    ax1.set_xlabel('Count')
    ax1.set_title('Top 15 Classes Distribution')
    ax1.legend()
    ax1.invert_yaxis()

    # Plot 2: Bounding box width distribution
    ax2 = plt.subplot(3, 3, 2)
    for stats in split_stats_list:
        ax2.hist(stats['bbox_widths'], bins=50, alpha=0.5, label=stats['split_name'])
    ax2.set_xlabel('Bounding Box Width (pixels)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Bounding Box Width Distribution')
    ax2.legend()
    ax2.set_xlim(0, 500)

    # Plot 3: Bounding box height distribution
    ax3 = plt.subplot(3, 3, 3)
    for stats in split_stats_list:
        ax3.hist(stats['bbox_heights'], bins=50, alpha=0.5, label=stats['split_name'])
    ax3.set_xlabel('Bounding Box Height (pixels)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Bounding Box Height Distribution')
    ax3.legend()
    ax3.set_xlim(0, 500)

    # Plot 4: Bounding box area distribution (log scale)
    ax4 = plt.subplot(3, 3, 4)
    for stats in split_stats_list:
        log_areas = np.log10(np.array(stats['bbox_areas']) + 1)
        ax4.hist(log_areas, bins=50, alpha=0.5, label=stats['split_name'])
    ax4.set_xlabel('Bounding Box Area (log10 scale)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Bounding Box Area Distribution')
    ax4.legend()

    # Plot 5: Objects per image distribution
    ax5 = plt.subplot(3, 3, 5)
    for stats in split_stats_list:
        ax5.hist(stats['objects_per_image'], bins=range(0, 30), alpha=0.5, label=stats['split_name'])
    ax5.set_xlabel('Objects per Image')
    ax5.set_ylabel('Frequency')
    ax5.set_title('Objects per Image Distribution')
    ax5.legend()

    # Plot 6: Width vs Height scatter
    ax6 = plt.subplot(3, 3, 6)
    for stats in split_stats_list:
        sample_size = min(1000, len(stats['bbox_widths']))
        indices = np.random.choice(len(stats['bbox_widths']), sample_size, replace=False)
        widths = [stats['bbox_widths'][i] for i in indices]
        heights = [stats['bbox_heights'][i] for i in indices]
        ax6.scatter(widths, heights, alpha=0.3, s=1, label=stats['split_name'])
    ax6.set_xlabel('Width (pixels)')
    ax6.set_ylabel('Height (pixels)')
    ax6.set_title('Bounding Box Aspect Ratios (1000 samples)')
    ax6.legend()
    ax6.set_xlim(0, 500)
    ax6.set_ylim(0, 500)
    ax6.plot([0, 500], [0, 500], 'k--', alpha=0.3, linewidth=1)

    # Plot 7: Total classes per split
    ax7 = plt.subplot(3, 3, 7)
    split_names = [s['split_name'] for s in split_stats_list]
    total_objects = [sum(s['class_counts'].values()) for s in split_stats_list]
    unique_classes = [len(s['class_counts']) for s in split_stats_list]

    x = np.arange(len(split_names))
    width = 0.35
    ax7.bar(x - width/2, total_objects, width, label='Total Objects')
    ax7.bar(x + width/2, [c * 100 for c in unique_classes], width, label='Unique Classes (×100)')
    ax7.set_xlabel('Split')
    ax7.set_ylabel('Count')
    ax7.set_title('Objects and Classes per Split')
    ax7.set_xticks(x)
    ax7.set_xticklabels(split_names)
    ax7.legend()

    # Plot 8: Class imbalance visualization (for train split)
    ax8 = plt.subplot(3, 3, 8)
    train_stats = [s for s in split_stats_list if s['split_name'] == 'train'][0]
    sorted_counts = sorted(train_stats['class_counts'].values(), reverse=True)
    ax8.plot(range(len(sorted_counts)), sorted_counts)
    ax8.set_xlabel('Class Rank')
    ax8.set_ylabel('Number of Instances')
    ax8.set_title('Class Imbalance (Train Set)')
    ax8.set_yscale('log')
    ax8.grid(True, alpha=0.3)

    # Plot 9: Small vs Large objects
    ax9 = plt.subplot(3, 3, 9)
    for stats in split_stats_list:
        areas = np.array(stats['bbox_areas'])
        small = np.sum(areas < 32*32)
        medium = np.sum((areas >= 32*32) & (areas < 96*96))
        large = np.sum(areas >= 96*96)
        ax9.bar([f"{stats['split_name']}\nSmall", f"{stats['split_name']}\nMedium",
                 f"{stats['split_name']}\nLarge"],
                [small, medium, large], alpha=0.7)
    ax9.set_ylabel('Count')
    ax9.set_title('Object Sizes (Small<32², Medium<96², Large≥96²)')
    ax9.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    output_path = VIZ_DIR / 'mapillary_dataset_analysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to: {output_path}")
    plt.close()


def sample_images_with_patches(split_name='train', num_samples=5):
    """Display sample images with their bounding boxes."""
    print(f"\n{'='*60}")
    print(f"Sampling images from {split_name} split")
    print(f"{'='*60}")

    image_keys = load_split_keys(split_name)

    # Filter to images with multiple objects
    candidates = []
    for key in image_keys[:1000]:  # Check first 1000
        ann = load_annotation(key)
        if ann and len(ann.get('objects', [])) >= 3:
            candidates.append((key, len(ann['objects'])))

    # Sort by number of objects and pick diverse samples
    candidates.sort(key=lambda x: x[1], reverse=True)
    sample_keys = [k for k, _ in candidates[:num_samples]]

    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    if num_samples == 1:
        axes = [axes]

    for idx, image_key in enumerate(sample_keys):
        annotation = load_annotation(image_key)
        image_path = IMAGES_DIR / f"{image_key}.jpg"

        if not image_path.exists():
            print(f"Image not found: {image_path}")
            continue

        img = Image.open(image_path)
        img_array = np.array(img)

        # Original image with boxes
        ax = axes[idx][0]
        ax.imshow(img_array)
        ax.set_title(f"Image: {image_key[:20]}...\n{len(annotation['objects'])} objects")
        ax.axis('off')

        # Draw bounding boxes
        for obj in annotation['objects']:
            bbox = obj['bbox']
            rect = plt.Rectangle(
                (bbox['xmin'], bbox['ymin']),
                bbox['xmax'] - bbox['xmin'],
                bbox['ymax'] - bbox['ymin'],
                fill=False, edgecolor='red', linewidth=2
            )
            ax.add_patch(rect)

        # Show 2 sample patches
        objects = annotation['objects']
        for patch_idx in range(min(2, len(objects))):
            obj = objects[patch_idx]
            bbox = obj['bbox']

            # Crop patch
            x1, y1 = int(bbox['xmin']), int(bbox['ymin'])
            x2, y2 = int(bbox['xmax']), int(bbox['ymax'])

            # Ensure valid crop
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_array.shape[1], x2), min(img_array.shape[0], y2)

            if x2 > x1 and y2 > y1:
                patch = img_array[y1:y2, x1:x2]

                ax = axes[idx][patch_idx + 1]
                ax.imshow(patch)
                label = obj['label']
                ax.set_title(f"Patch {patch_idx+1}: {label[:30]}\n{x2-x1}×{y2-y1}px")
                ax.axis('off')

    plt.tight_layout()
    output_path = VIZ_DIR / 'mapillary_sample_patches.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved sample patches to: {output_path}")
    plt.close()


def analyze_class_hierarchy():
    """Analyze the hierarchical structure of class labels."""
    print(f"\n{'='*60}")
    print("Analyzing Class Hierarchy")
    print(f"{'='*60}")

    train_keys = load_split_keys('train')
    all_labels = set()

    for key in tqdm(train_keys, desc="Collecting labels"):
        ann = load_annotation(key)
        if ann:
            for obj in ann.get('objects', []):
                all_labels.add(obj['label'])

    # Parse hierarchical structure (labels are formatted as category--type--variant)
    hierarchy = defaultdict(lambda: defaultdict(set))

    for label in all_labels:
        parts = label.split('--')
        if len(parts) >= 2:
            category = parts[0]
            sign_type = parts[1]
            variant = parts[2] if len(parts) > 2 else 'default'
            hierarchy[category][sign_type].add(variant)

    print(f"\nTotal unique labels: {len(all_labels)}")
    print(f"Top-level categories: {len(hierarchy)}")

    print("\n--- Category Structure ---")
    for category in sorted(hierarchy.keys()):
        sign_types = hierarchy[category]
        total_variants = sum(len(variants) for variants in sign_types.values())
        print(f"\n{category} ({len(sign_types)} types, {total_variants} variants)")

        # Show top types in this category
        for sign_type in sorted(sign_types.keys())[:5]:
            variants = sign_types[sign_type]
            print(f"  - {sign_type}: {len(variants)} variant(s)")


def save_statistics(split_stats_list):
    """Save statistics to JSON files."""
    print("\n" + "="*60)
    print("Saving statistics to JSON...")
    print("="*60)

    for stats in split_stats_list:
        split_name = stats['split_name']
        output_file = STATS_DIR / f'{split_name}_statistics.json'

        # Convert Counter and numpy types to serializable formats
        serializable_stats = {
            'split_name': split_name,
            'num_images': len(stats['image_keys']),
            'total_objects': sum(stats['class_counts'].values()),
            'unique_classes': len(stats['class_counts']),
            'class_distribution': dict(stats['class_counts'].most_common()),
            'bbox_statistics': {
                'width': {
                    'mean': float(np.mean(stats['bbox_widths'])) if stats['bbox_widths'] else 0,
                    'median': float(np.median(stats['bbox_widths'])) if stats['bbox_widths'] else 0,
                    'min': float(np.min(stats['bbox_widths'])) if stats['bbox_widths'] else 0,
                    'max': float(np.max(stats['bbox_widths'])) if stats['bbox_widths'] else 0,
                    'std': float(np.std(stats['bbox_widths'])) if stats['bbox_widths'] else 0,
                },
                'height': {
                    'mean': float(np.mean(stats['bbox_heights'])) if stats['bbox_heights'] else 0,
                    'median': float(np.median(stats['bbox_heights'])) if stats['bbox_heights'] else 0,
                    'min': float(np.min(stats['bbox_heights'])) if stats['bbox_heights'] else 0,
                    'max': float(np.max(stats['bbox_heights'])) if stats['bbox_heights'] else 0,
                    'std': float(np.std(stats['bbox_heights'])) if stats['bbox_heights'] else 0,
                },
                'area': {
                    'mean': float(np.mean(stats['bbox_areas'])) if stats['bbox_areas'] else 0,
                    'median': float(np.median(stats['bbox_areas'])) if stats['bbox_areas'] else 0,
                    'min': float(np.min(stats['bbox_areas'])) if stats['bbox_areas'] else 0,
                    'max': float(np.max(stats['bbox_areas'])) if stats['bbox_areas'] else 0,
                    'std': float(np.std(stats['bbox_areas'])) if stats['bbox_areas'] else 0,
                }
            },
            'objects_per_image': {
                'mean': float(np.mean(stats['objects_per_image'])) if stats['objects_per_image'] else 0,
                'median': float(np.median(stats['objects_per_image'])) if stats['objects_per_image'] else 0,
                'min': int(np.min(stats['objects_per_image'])) if stats['objects_per_image'] else 0,
                'max': int(np.max(stats['objects_per_image'])) if stats['objects_per_image'] else 0,
            },
            'property_counts': dict(stats['property_counts'])
        }

        with open(output_file, 'w') as f:
            json.dump(serializable_stats, f, indent=2)

        print(f"Saved {split_name} statistics to: {output_file}")


def main():
    """Main exploration function."""
    print("="*60)
    print("Mapillary Traffic Sign Dataset Explorer")
    print("="*60)

    # Setup output directories
    setup_output_directories()

    # Analyze all splits
    split_stats = []
    for split in ['train', 'val', 'test']:
        stats = analyze_split(split)
        split_stats.append(stats)

    # Analyze class hierarchy
    analyze_class_hierarchy()

    # Save statistics to JSON
    save_statistics(split_stats)

    # Create visualizations
    plot_statistics(split_stats)

    # Sample images with patches
    sample_images_with_patches(split_name='train', num_samples=5)

    print("\n" + "="*60)
    print("Exploration complete!")
    print("="*60)
    print("\nGenerated files:")
    print(f"  Visualizations:")
    print(f"    - {VIZ_DIR / 'mapillary_dataset_analysis.png'}")
    print(f"    - {VIZ_DIR / 'mapillary_sample_patches.png'}")
    print(f"  Statistics:")
    for split in ['train', 'val', 'test']:
        print(f"    - {STATS_DIR / f'{split}_statistics.json'}")


if __name__ == "__main__":
    main()
