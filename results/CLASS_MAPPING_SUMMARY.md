# MTSD Class Mapping Summary for Professor

**Date**: 2026-02-02
**Dataset**: Mapillary Traffic Sign Dataset (MTSD) v2 Fully Annotated
**Purpose**: Map MTSD classes to required categories for EfficientNet classifier

---

## Overview

- **Total Training Images**: 36,589
- **Total Training Objects**: 180,286
- **Unique MTSD Classes**: 401
- **Mapped to Required Categories**: 21,582 objects (12.0%)
- **"other-sign" class**: 118,782 objects (not used)

---

## Required Categories Mapping

### ✅ Well-Represented Categories (>500 instances)

| Category | Train Count | Val Count | MTSD Labels Mapped | Status |
|----------|-------------|-----------|-------------------|---------|
| **Speed Limit** | 5,634 | 819 | 31 variants | ✅ Excellent |
| **Pedestrian Crossing** | 3,522 | 496 | 9 variants | ✅ Excellent |
| **Yield** | 2,428 | 347 | 1 variant | ✅ Good |
| **Do Not Enter** | 2,231 | 317 | 6 variants | ✅ Good |
| **Turn Right Only** | 1,306 | 185 | 8 variants | ✅ Good |
| **Turn Left Only** | 1,290 | 198 | 7 variants | ✅ Good |
| **Stop** | 1,302 | 189 | 3 variants | ✅ Good |
| **Go Straight Only** | 947 | 134 | 3 variants | ✅ Adequate |
| **Railroad Crossing** | 839 | 128 | 11 variants | ✅ Adequate |
| **No U-Turn** | 560 | 77 | 3 variants | ✅ Adequate |
| **Roadwork** | 506 | 75 | 5 variants | ✅ Adequate |
| **No Left Turn** | 502 | 74 | 3 variants | ✅ Adequate |

### ⚠️ Under-Represented Categories (<500 instances)

| Category | Train Count | Val Count | Status |
|----------|-------------|-----------|---------|
| **No Right Turn** | 408 | 57 | ⚠️ Will need heavy augmentation |
| **No Straight** | 93 | 17 | ⚠️ Very few examples |
| **Detour** | 14 | 1 | ⚠️ Almost no examples |

---

## Speed Limit Breakdown

**Question from Professor**: Should we use OCR or flat classification for speed limits?

### Speed Distribution (Training Set)

| Speed | Count | Speed | Count | Speed | Count |
|-------|-------|-------|-------|-------|-------|
| 5 | 94 | 40 | 992 | 80 | 390 |
| 10 | 101 | 45 | 125 | 90 | 241 |
| 15 | 24 | 50 | 640 | 100 | 251 |
| 20 | 210 | 55 | 126 | 110 | 105 |
| 25 | 222 | 60 | 605 | 120 | 94 |
| 30 | 768 | 65 | 26 | LED-* | 162 |
| 35 | 140 | 70 | 303 | | |

**Total Speed Limit Signs**: 5,619
**Unique Speed Values**: 22

### Recommendation: **OCR APPROACH**

**Reasons**:
1. 22 different speed values would require 22 separate classes
2. Some speeds have very few examples (15, 65 have <30 instances)
3. LED signs need special handling
4. OCR allows flexibility for new/unseen speed values
5. More scalable for international deployment

**Alternative**: If flat classification is preferred, **group speeds** into ranges:
- Low: 5-30 km/h
- Medium: 35-60 km/h
- High: 65-100 km/h
- Very High: 110-120 km/h

---

## Questions from Professor

### 1. "straight only (do we have?)"
**Answer**: ✅ **YES** - 947 instances in training set
- `regulatory--go-straight--g1`: 423
- `regulatory--one-way-straight--g1`: 465
- `regulatory--go-straight--g3`: 59

### 2. "no straight (do we have?)"
**Answer**: ✅ **YES** - but very few: 93 instances
- `regulatory--no-straight-through--g1`: 68
- `regulatory--no-straight-through--g2`: 25
- ⚠️ **Will need heavy augmentation**

### 3. "Do you think is there anything we might need based on our excel that I'm missing?"

**Potentially Missing Categories to Discuss**:

#### High-Priority Additions (>1000 instances):
1. **Keep Right/Left Signs** (2,489 total)
   - `regulatory--keep-right--*`: 1,659 instances
   - `regulatory--keep-left--*`: 519 instances
   - Common in lane control scenarios

2. **No Parking** (2,076 total)
   - `regulatory--no-parking--*`: 2,076 instances
   - Very common urban sign

3. **Priority Road** (1,049 instances)
   - `regulatory--priority-road--*`: 1,049 instances
   - Important for right-of-way

4. **No Stopping** (1,591 total)
   - `regulatory--no-stopping--*`: 1,591 instances
   - Different from no parking

#### Medium-Priority Additions (500-1000 instances):
5. **Curve Warning** (1,363 total)
   - `warning--curve-left--*`: 685 instances
   - `warning--curve-right--*`: 678 instances

6. **Roundabout** (367 instances)
   - `regulatory--roundabout--*`: 367 instances

7. **Road Bump** (852 instances)
   - `warning--road-bump--*`: 852 instances

---

## MTSD Label Structure

MTSD labels follow pattern: `{category}--{type}--{variant}`

**Examples**:
- `regulatory--stop--g1` → Regulatory category, stop sign, variant g1
- `warning--pedestrians-crossing--g4` → Warning category, pedestrian crossing, variant g4
- `information--parking--g1` → Information category, parking sign, variant g1

The **variant (g1, g2, etc.)** represents different visual designs from different countries.

---

## Dataset Creation Recommendations

Based on professor's requirements:

### 1. **1.2x Crop Strategy**
```python
# Pseudo-code for patch extraction
bbox_width = bbox['xmax'] - bbox['xmin']
bbox_height = bbox['ymax'] - bbox['ymin']

# Expand by 1.2x
center_x = (bbox['xmin'] + bbox['xmax']) / 2
center_y = (bbox['ymin'] + bbox['ymax']) / 2

new_width = bbox_width * 1.2
new_height = bbox_height * 1.2

crop_xmin = center_x - new_width / 2
crop_xmax = center_x + new_width / 2
crop_ymin = center_y - new_height / 2
crop_ymax = center_y + new_height / 2

# Clip to image boundaries and extract patch
```

### 2. **Resize to 128x128**
- Use for EfficientNet-B0 or MobileNetV2
- Maintains aspect ratio with padding OR
- Direct resize (may distort but works for traffic signs)

### 3. **Class Weighting** (ESSENTIAL)
```python
# Inverse frequency weighting
class_weights = {}
total_samples = sum(class_counts.values())
for class_name, count in class_counts.items():
    class_weights[class_name] = total_samples / (len(class_counts) * count)
```

### 4. **Augmentation Strategy**
For classes with <500 examples:
- Rotation: ±15°
- Brightness: ±30%
- Contrast: ±30%
- Gaussian blur: σ=0-2
- Simulated occlusion: 10-20% of patch
- Random crop: 0.8-1.0 scale
- Horizontal flip: NO (changes sign meaning)

---

## Next Steps

1. ✅ **Class mapping defined** → Saved to `results/statistics/class_mapping.json`

2. **Discuss with Professor**:
   - Should we add "Keep Right/Left" signs? (2,489 instances available)
   - Should we add "No Parking"? (2,076 instances)
   - Confirm: Detour signs can be dropped? (only 14 examples)
   - Confirm: OCR for speed limits vs flat classification?

3. **Create Dataset Pipeline**:
   - Extract 1.2x crops from MTSD using provided labels
   - Resize to 128x128
   - Apply augmentation
   - Save in train/val structure

4. **Train EfficientNet Classifier**:
   - Start with EfficientNet-B0 (128x128 input)
   - Use class weighting or focal loss
   - Validate on val split

5. **Later**: Integrate with YOLOPX detection pipeline

---

## Files Generated

1. `results/statistics/train_statistics.json` - Full training set statistics
2. `results/statistics/val_statistics.json` - Validation set statistics
3. `results/statistics/class_mapping.json` - Category mapping configuration
4. `results/visualizations/mapillary_dataset_analysis.png` - Visual analysis
5. `results/visualizations/mapillary_sample_patches.png` - Sample patches
6. `CLASS_MAPPING_SUMMARY.md` - This document

---

## Summary for Professor

**Available for Required Categories**:
- ✅ 12 out of 15 categories have adequate data (>400 instances)
- ⚠️ 3 categories need attention:
  - **Detour**: 14 instances (consider dropping or combining with other category)
  - **No Straight**: 93 instances (heavy augmentation needed)
  - **No Right Turn**: 408 instances (augmentation recommended)

**Speed Limit Recommendation**: Use OCR approach due to 22 different values and imbalanced distribution.

**Additional Signs to Consider**: Keep Right/Left (2,489), No Parking (2,076), Priority Road (1,049) - all have excellent representation.
