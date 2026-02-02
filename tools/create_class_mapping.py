#!/usr/bin/env python3
"""
Create mapping from MTSD classes to required classification categories.
Analyzes which MTSD signs map to each required category and provides statistics.
"""

import json
from pathlib import Path
from collections import defaultdict, Counter


# Required categories from professor
REQUIRED_CATEGORIES = [
    'stop',
    'yield',
    'do_not_enter',
    'pedestrian_crossing',
    'railroad_crossing',
    'detour',
    'roadwork',
    'turn_right_only',
    'turn_left_only',
    'go_straight_only',
    'speed_limit',  # Will be broken down by speed
    'no_left_turn',
    'no_u_turn',
    'no_right_turn',
    'no_straight',
]


def create_mtsd_to_required_mapping():
    """
    Create mapping from MTSD label patterns to required categories.
    Returns dict: {required_category: [list of MTSD label patterns]}
    """
    mapping = {
        'stop': [
            'regulatory--stop--',
        ],
        'yield': [
            'regulatory--yield--',
        ],
        'do_not_enter': [
            'regulatory--no-entry--',
            'regulatory--road-closed-to-vehicles--',
            'regulatory--road-closed--',
            'regulatory--wrong-way--',
        ],
        'pedestrian_crossing': [
            'information--pedestrians-crossing--',
            'warning--pedestrians-crossing--',
        ],
        'railroad_crossing': [
            'warning--railroad-crossing--',
            'warning--railroad-crossing-with-barriers--',
            'warning--railroad-crossing-without-barriers--',
            'warning--railroad-intersection--',
        ],
        'detour': [
            'regulatory--detour-',
        ],
        'roadwork': [
            'warning--roadworks--',
        ],
        'turn_right_only': [
            'regulatory--turn-right--',
            'regulatory--one-way-right--',
            'regulatory--turn-right-ahead--',
        ],
        'turn_left_only': [
            'regulatory--turn-left--',
            'regulatory--one-way-left--',
            'regulatory--turn-left-ahead--',
        ],
        'go_straight_only': [
            'regulatory--go-straight--',
            'regulatory--one-way-straight--',
        ],
        'speed_limit': [
            'regulatory--maximum-speed-limit-',
            'regulatory--truck-speed-limit-',
            'regulatory--minimum-speed-',
            'information--minimum-speed-',
        ],
        'no_left_turn': [
            'regulatory--no-left-turn--',
        ],
        'no_u_turn': [
            'regulatory--no-u-turn--',
        ],
        'no_right_turn': [
            'regulatory--no-right-turn--',
        ],
        'no_straight': [
            'regulatory--no-straight-through--',
        ],
    }

    return mapping


def match_label_to_category(label, mapping):
    """Check if a label matches any pattern for each category."""
    matched_categories = []

    for category, patterns in mapping.items():
        for pattern in patterns:
            if label.startswith(pattern):
                matched_categories.append(category)
                break

    return matched_categories


def analyze_mapping(stats_file):
    """Analyze the MTSD to required category mapping."""
    print("="*80)
    print("MTSD to Required Categories Mapping Analysis")
    print("="*80)

    # Load statistics
    with open(stats_file, 'r') as f:
        stats = json.load(f)

    class_distribution = stats['class_distribution']
    mapping = create_mtsd_to_required_mapping()

    # Collect statistics
    category_stats = defaultdict(lambda: {'count': 0, 'labels': []})
    speed_limit_breakdown = Counter()
    unmapped_labels = []

    for label, count in class_distribution.items():
        categories = match_label_to_category(label, mapping)

        if not categories:
            # Skip 'other-sign' as it's expected to be unmapped
            if label != 'other-sign':
                unmapped_labels.append((label, count))

        for category in categories:
            category_stats[category]['count'] += count
            category_stats[category]['labels'].append((label, count))

            # Special handling for speed limits
            if category == 'speed_limit':
                # Extract speed value
                if 'speed-limit-' in label:
                    parts = label.split('speed-limit-')[1]
                    speed = parts.split('--')[0]
                    speed_limit_breakdown[speed] += count

    # Print results by category
    print("\n" + "="*80)
    print("REQUIRED CATEGORIES STATISTICS")
    print("="*80)

    total_mapped = 0
    for category in REQUIRED_CATEGORIES:
        stat = category_stats[category]
        count = stat['count']
        total_mapped += count

        print(f"\n### {category.upper().replace('_', ' ')} ###")
        print(f"Total instances: {count:,}")
        print(f"Unique MTSD labels: {len(stat['labels'])}")

        # Show top labels for this category
        if stat['labels']:
            print(f"Top MTSD labels:")
            sorted_labels = sorted(stat['labels'], key=lambda x: x[1], reverse=True)
            for i, (label, lcount) in enumerate(sorted_labels[:10], 1):
                print(f"  {i:2d}. {label:60s} : {lcount:6,}")

            if len(sorted_labels) > 10:
                remaining = sum(c for _, c in sorted_labels[10:])
                print(f"      ... and {len(sorted_labels)-10} more labels ({remaining:,} instances)")

    # Special breakdown for speed limits
    print("\n" + "="*80)
    print("SPEED LIMIT BREAKDOWN (by speed value)")
    print("="*80)
    print("\nThis will help decide: OCR vs separate classes for each speed\n")

    for speed, count in sorted(speed_limit_breakdown.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 999):
        print(f"  {speed:>3s} km/h or mph : {count:6,} instances")

    print(f"\nTotal speed limit signs: {sum(speed_limit_breakdown.values()):,}")
    print(f"Unique speed values: {len(speed_limit_breakdown)}")

    # Summary statistics
    print("\n" + "="*80)
    print("MAPPING SUMMARY")
    print("="*80)
    print(f"Total objects in dataset: {stats['total_objects']:,}")

    if stats['total_objects'] > 0:
        print(f"Objects mapped to required categories: {total_mapped:,} ({total_mapped/stats['total_objects']*100:.1f}%)")
        print(f"Objects in 'other-sign': {class_distribution.get('other-sign', 0):,}")
    else:
        print("⚠️  WARNING: No objects found in this split (annotations may not be available)")

    print(f"Unique MTSD labels: {stats['unique_classes']}")
    print(f"Unmapped labels (excluding 'other-sign'): {len(unmapped_labels)}")

    # Show some unmapped labels (potentially useful ones)
    if unmapped_labels:
        print("\n" + "="*80)
        print("POTENTIALLY USEFUL UNMAPPED SIGNS")
        print("="*80)
        print("\nThese signs might be relevant but aren't currently mapped:")

        # Sort by count and show top unmapped
        unmapped_labels.sort(key=lambda x: x[1], reverse=True)

        # Filter for potentially traffic-relevant signs
        relevant_unmapped = []
        for label, count in unmapped_labels[:50]:
            # Skip very rare signs and complementary/information signs
            if count >= 20 and not label.startswith('complementary--'):
                relevant_unmapped.append((label, count))

        for label, count in relevant_unmapped[:30]:
            print(f"  {label:60s} : {count:6,}")

    # Missing categories check
    print("\n" + "="*80)
    print("MISSING/RARE CATEGORIES CHECK")
    print("="*80)

    for category in REQUIRED_CATEGORIES:
        count = category_stats[category]['count']
        if count == 0:
            print(f"⚠️  {category.upper()}: NO INSTANCES FOUND")
        elif count < 100:
            print(f"⚠️  {category.upper()}: Only {count} instances (might need augmentation)")

    return {
        'category_stats': category_stats,
        'speed_limit_breakdown': speed_limit_breakdown,
        'unmapped_labels': unmapped_labels,
        'mapping': mapping,
        'total_mapped': total_mapped
    }


def save_mapping_config(output_file='class_mapping.json'):
    """Save the mapping configuration to a JSON file."""
    mapping = create_mtsd_to_required_mapping()

    config = {
        'required_categories': REQUIRED_CATEGORIES,
        'mtsd_to_required_mapping': mapping,
        'description': 'Mapping from MTSD label patterns to required classification categories'
    }

    project_root = Path(__file__).parent.parent
    output_path = project_root / 'results' / 'statistics' / output_file

    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"\nSaved mapping configuration to: {output_path}")
    return output_path


def generate_recommendations(analysis_results):
    """Generate recommendations based on the analysis."""
    print("\n" + "="*80)
    print("RECOMMENDATIONS FOR PROFESSOR")
    print("="*80)

    speed_breakdown = analysis_results['speed_limit_breakdown']

    print("\n1. SPEED LIMIT STRATEGY:")
    if len(speed_breakdown) <= 15 and min(speed_breakdown.values()) >= 50:
        print("   ✓ Recommendation: FLAT CLASSIFICATION")
        print("     - Limited number of speed values")
        print("     - Each speed has sufficient examples")
        print("     - Easier to train and deploy")
    else:
        print("   ✓ Recommendation: OCR APPROACH")
        print("     - Many different speed values")
        print("     - Some speeds have very few examples")
        print("     - OCR would be more flexible")

    print("\n2. MISSING SIGNS TO DISCUSS:")
    category_stats = analysis_results['category_stats']

    missing_or_rare = []
    for cat in REQUIRED_CATEGORIES:
        count = category_stats[cat]['count']
        if count < 100:
            missing_or_rare.append(f"   - {cat}: {count} instances")

    if missing_or_rare:
        print("   The following categories have few examples:")
        for msg in missing_or_rare:
            print(msg)
    else:
        print("   ✓ All required categories have sufficient examples")

    print("\n3. POTENTIALLY USEFUL ADDITIONAL SIGNS:")
    unmapped = analysis_results['unmapped_labels']

    # Suggest some common signs that might be useful
    suggestions = []
    for label, count in unmapped:
        if count >= 100:
            if 'keep-right' in label or 'keep-left' in label:
                suggestions.append(f"   - Keep right/left: {label} ({count} instances)")
            elif 'priority' in label:
                suggestions.append(f"   - Priority signs: {label} ({count} instances)")
            elif 'no-parking' in label:
                suggestions.append(f"   - No parking: {label} ({count} instances)")

    if suggestions:
        print("   Consider adding these common signs:")
        for s in suggestions[:10]:
            print(s)

    print("\n4. DATA AUGMENTATION:")
    print("   ✓ Recommendation: NEEDED")
    print("     - Use heavy augmentation for classes with < 500 examples")
    print("     - Rotation, brightness, blur, occlusion")
    print("     - Consider the 1.2x crop strategy mentioned")

    print("\n5. CLASS WEIGHTING:")
    print("   ✓ Recommendation: ESSENTIAL")
    print("     - Large class imbalance present")
    print("     - Use inverse frequency weighting or focal loss")


def main():
    """Main analysis function."""
    # Analyze all splits
    project_root = Path(__file__).parent.parent
    stats_dir = project_root / 'results' / 'statistics'

    train_results = None

    for split in ['train', 'val', 'test']:
        stats_file = stats_dir / f'{split}_statistics.json'

        if not stats_file.exists():
            print(f"Warning: {stats_file} not found. Run explore_mapillary.py first.")
            continue

        # Check if split has data
        with open(stats_file, 'r') as f:
            stats = json.load(f)

        if stats['total_objects'] == 0:
            print(f"\nSkipping {split.upper()} split (no annotations available)")
            continue

        print(f"\n{'='*80}")
        print(f"ANALYZING {split.upper()} SPLIT")
        print(f"{'='*80}")

        results = analyze_mapping(stats_file)

        # Save train results for recommendations
        if split == 'train':
            train_results = results

    # Generate recommendations based on train split
    if train_results:
        generate_recommendations(train_results)

    # Save mapping configuration
    save_mapping_config()

    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)


if __name__ == "__main__":
    main()
