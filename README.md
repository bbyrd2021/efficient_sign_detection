# EfficientNet Traffic Sign Detection

Traffic sign classification using EfficientNet on the Mapillary Traffic Sign Dataset (MTSD).

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> Traffic sign classification using EfficientNet on the Mapillary Traffic Sign Dataset (MTSD)

[Features](#key-features) • [Installation](#installation) • [Usage](#usage) • [Results](#results) • [Contributing](#contributing)

## Project Overview

This project implements a two-stage traffic sign recognition pipeline:
1. **YOLOPX** - Detects traffic signs (bounding boxes)
2. **EfficientNet** - Classifies detected signs into categories

This repository focuses on **Stage 2: Classification** with EfficientNet.

## Dataset

**Source**: Mapillary Traffic Sign Dataset (MTSD) v2 Fully Annotated
- **Training**: 36,589 images → 21,582 traffic sign patches
- **Validation**: 5,319 images → 3,114 traffic sign patches
- **Categories**: 15 traffic sign types

### Categories

| Category | Train Patches | Val Patches |
|----------|---------------|-------------|
| Speed Limit | 5,634 | 819 |
| Pedestrian Crossing | 3,522 | 496 |
| Yield | 2,428 | 347 |
| Do Not Enter | 2,231 | 317 |
| Turn Right Only | 1,306 | 185 |
| Turn Left Only | 1,290 | 198 |
| Stop | 1,302 | 189 |
| Go Straight Only | 947 | 134 |
| Railroad Crossing | 839 | 128 |
| No U-Turn | 560 | 77 |
| Roadwork | 506 | 75 |
| No Left Turn | 502 | 74 |
| No Right Turn | 408 | 57 |
| No Straight | 93 | 17 |
| Detour | 14 | 1 |

## Project Structure

```
eff_sign_detection/
├── tools/
│   ├── explore_mapillary.py        # Dataset exploration
│   ├── create_class_mapping.py     # Class mapping analysis
│   ├── generate_patch_dataset.py   # Extract patches from MTSD
│   └── README.md                    # Tools documentation
├── train.py                         # Training script
├── evaluate.py                      # Evaluation script
├── requirements.txt                 # Python dependencies
├── results/
│   ├── visualizations/              # Dataset visualizations
│   ├── statistics/                  # Dataset statistics
│   └── CLASS_MAPPING_SUMMARY.md     # Detailed analysis
└── experiments/                     # Training checkpoints & logs
```

## Installation

### 1. Setup Conda Environment

```bash
conda create -n eff_sign_det python=3.10
conda activate eff_sign_det
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- PyTorch >= 2.0.0 (with CUDA support recommended)
- torchvision >= 0.15.0
- OpenCV
- NumPy, Matplotlib, Seaborn
- TensorBoard
- scikit-learn

## Usage

### Step 1: Explore Dataset

```bash
python tools/explore_mapillary.py
```

Generates:
- `results/visualizations/mapillary_dataset_analysis.png`
- `results/visualizations/mapillary_sample_patches.png`
- `results/statistics/{train,val,test}_statistics.json`

### Step 2: Analyze Class Mapping

```bash
python tools/create_class_mapping.py
```

Generates:
- `results/statistics/class_mapping.json`
- Console output with recommendations

### Step 3: Generate Patch Dataset

```bash
python tools/generate_patch_dataset.py
```

**What it does:**
- Extracts 1.2x expanded crops around each bounding box
- Resizes to 128×128 with padding
- Organizes into train/val splits by category
- Computes class weights for training

**Output:** `/data/datasets/mtsd_patches_128/`

**Options:**
```bash
# Custom expansion
python tools/generate_patch_dataset.py --expansion 1.3

# Larger patches (for EfficientNet-B2)
python tools/generate_patch_dataset.py --patch-size 224

# Include ambiguous signs
python tools/generate_patch_dataset.py --no-skip-ambiguous
```

### Step 4: Train Model

```bash
# Basic training (EfficientNet-B0)
python train.py

# With custom parameters
python train.py \
    --model efficientnet_b0 \
    --epochs 50 \
    --batch-size 32 \
    --lr 0.001 \
    --use-class-weights

# Train EfficientNet-B1
python train.py --model efficientnet_b1 --image-size 240

# Resume training
python train.py --resume experiments/efficientnet_b0_YYYYMMDD_HHMMSS/best.pth
```

**Training options:**
- `--model`: efficientnet_b0, efficientnet_b1, efficientnet_b2
- `--epochs`: Number of epochs (default: 50)
- `--batch-size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)
- `--use-class-weights`: Use inverse frequency weighting
- `--scheduler`: step, cosine, plateau
- `--pretrained`: Use ImageNet pretrained weights (default: True)

**Outputs:**
```
experiments/efficientnet_b0_YYYYMMDD_HHMMSS/
├── best.pth              # Best model checkpoint
├── last.pth              # Last epoch checkpoint
├── config.json           # Training configuration
└── logs/                 # TensorBoard logs
```

**Monitor training:**
```bash
tensorboard --logdir experiments/efficientnet_b0_YYYYMMDD_HHMMSS/logs
```

### Step 5: Evaluate Model

```bash
python evaluate.py --checkpoint experiments/efficientnet_b0_YYYYMMDD_HHMMSS/best.pth
```

**Outputs:**
- `evaluation_results.json` - Detailed metrics
- `confusion_matrix.png` - Confusion matrix heatmap
- `per_class_metrics.png` - Per-class performance chart
- `misclassified_samples.json` - Top-100 confident mistakes

## Key Features

### Data Augmentation (Training)
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation)
- Random sharpness adjustment
- Gaussian blur
- Standard ImageNet normalization

### Class Weighting
Automatically computed inverse frequency weights to handle class imbalance:
```python
weight = total_samples / (num_classes * class_count)
```

### Model Architecture
- **EfficientNet-B0**: 128×128 input, ~5.3M parameters
- **EfficientNet-B1**: 240×240 input, ~7.8M parameters
- **EfficientNet-B2**: 260×260 input, ~9.2M parameters

All models use ImageNet pretrained weights by default.

### Learning Rate Scheduling
- **Step**: LR decay at fixed intervals
- **Cosine**: Cosine annealing
- **Plateau**: Reduce on validation plateau

## Results

*(To be updated after training)*

Expected performance:
- **Overall Accuracy**: >90% on validation set
- **Rare classes** (detour, no_straight): Lower accuracy due to limited data

## Notes & Recommendations

### Class Imbalance
- **Detour**: Only 14 training samples - consider dropping
- **No Straight**: 93 samples - needs heavy augmentation
- **Speed Limit**: 5,634 samples - well represented

### Speed Limit Handling
The dataset contains 22 different speed limit values. Two approaches:
1. **Flat classification**: Treat each speed as a separate class
2. **OCR approach**: Single "speed_limit" class + OCR for digit recognition

**Recommendation**: OCR approach for flexibility and scalability.

### Data Augmentation Strategy
For classes with <500 examples:
- Rotation: ±15°
- Brightness: ±30%
- Contrast: ±30%
- Gaussian blur
- Simulated occlusion

**DO NOT** use horizontal flip - it changes sign meaning!

### Integration with YOLOPX
1. YOLOPX detects sign bounding boxes
2. Extract 1.2x crop from original image
3. Resize to 128×128
4. Feed to EfficientNet classifier
5. Return sign category

## References

- **Dataset**: [Mapillary Traffic Sign Dataset](https://www.mapillary.com/dataset/trafficsign)
- **Paper**: [The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale](https://arxiv.org/abs/1909.04422)
- **EfficientNet**: [EfficientNet: Rethinking Model Scaling for CNNs](https://arxiv.org/abs/1905.11946)

## Professor's Requirements

✅ **1.2x Crop Strategy**: Implemented in `generate_patch_dataset.py`
✅ **128×128 Patches**: Default size (configurable)
✅ **Class Weighting**: Automatic computation and application
✅ **Offline Dataset Creation**: Uses MTSD labels, not YOLOPX predictions
✅ **Train/Val Splits**: Organized by MTSD splits
✅ **EfficientNet/MobileNet**: EfficientNet-B0/B1/B2 supported

## License

This project uses the Mapillary Traffic Sign Dataset, which is provided under its own license. Please refer to the dataset documentation for details.

## Contact

For questions about this implementation, refer to the project documentation or consult with your professor.
