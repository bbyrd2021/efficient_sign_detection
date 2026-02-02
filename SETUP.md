# Setup Guide

This guide will help you set up the project from scratch.

## Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (recommended) with appropriate drivers
- At least 10GB of free disk space for the dataset
- Git

## Step-by-Step Setup

### 1. Clone the Repository

```bash
git clone https://github.com/[your-username]/eff_sign_detection.git
cd eff_sign_detection
```

### 2. Create Conda Environment

```bash
conda create -n eff_sign_det python=3.10
conda activate eff_sign_det
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** If you encounter NumPy compatibility issues, explicitly install NumPy 1.x:

```bash
pip install "numpy<2" --force-reinstall
```

### 4. Download Mapillary Traffic Sign Dataset

1. Visit the [Mapillary Traffic Sign Dataset](https://www.mapillary.com/dataset/trafficsign) page
2. Download the **v2 Fully Annotated** version
3. Extract to `/data/datasets/mapillary-signs/` (or your preferred location)

Expected structure:
```
/data/datasets/mapillary-signs/
├── train/
│   ├── images/
│   └── annotations.json
├── val/
│   ├── images/
│   └── annotations.json
└── test/
    └── images/
```

### 5. Explore the Dataset (Optional)

```bash
python tools/explore_mapillary.py
```

This generates visualizations and statistics in `results/`.

### 6. Create Class Mapping (Optional)

```bash
python tools/create_class_mapping.py
```

This analyzes how MTSD classes map to the 15 required categories.

### 7. Generate Patch Dataset

This is the most important step - it extracts and organizes the training patches:

```bash
python tools/generate_patch_dataset.py
```

**Options:**
- `--data-root`: Path to MTSD dataset (default: `/data/datasets/mapillary-signs`)
- `--output-root`: Output directory (default: `/data/datasets/mtsd_patches_128`)
- `--patch-size`: Patch size (default: 128)
- `--expansion`: Crop expansion factor (default: 1.2)

This will create:
- `train/` - 21,478 training patches organized by class
- `val/` - 3,097 validation patches organized by class
- `class_weights.json` - Computed class weights for training
- `dataset_metadata.json` - Dataset statistics

### 8. Train the Model

```bash
python train.py --model efficientnet_b0 --epochs 50 --use-class-weights
```

Training outputs are saved to `experiments/efficientnet_b0_YYYYMMDD_HHMMSS/`.

Monitor training with TensorBoard:
```bash
tensorboard --logdir experiments/efficientnet_b0_YYYYMMDD_HHMMSS/logs
```

### 9. Evaluate the Model

```bash
python evaluate.py --checkpoint experiments/efficientnet_b0_YYYYMMDD_HHMMSS/best.pth
```

This generates:
- `evaluation_results.json` - Detailed metrics
- `confusion_matrix.png` - Confusion matrix visualization
- `per_class_metrics.png` - Per-class performance chart
- `misclassified_samples.json` - Analysis of mistakes

### 10. Run Inference Demo

```bash
python demo.py --checkpoint experiments/efficientnet_b0_YYYYMMDD_HHMMSS/best.pth --image samples/your_image.png
```

## Troubleshooting

### CUDA Out of Memory

Reduce batch size:
```bash
python train.py --batch-size 16
```

### NumPy Version Conflict

Force install NumPy 1.x:
```bash
pip install "numpy<2" --force-reinstall
```

### Dataset Not Found

Make sure the dataset paths match your system:
- Update `--data-root` in `generate_patch_dataset.py`
- Update `--data-root` in `train.py` and `evaluate.py`

### No CUDA Available

The code automatically falls back to CPU, but training will be slower. To force CPU:
```bash
python train.py --device cpu
```

## Quick Start (With Pre-generated Dataset)

If you already have the patch dataset at `/data/datasets/mtsd_patches_128/`:

```bash
# 1. Setup environment
conda create -n eff_sign_det python=3.10
conda activate eff_sign_det
pip install -r requirements.txt

# 2. Train
python train.py

# 3. Evaluate
python evaluate.py --checkpoint experiments/efficientnet_b0_YYYYMMDD_HHMMSS/best.pth

# 4. Demo
python demo.py --checkpoint experiments/efficientnet_b0_YYYYMMDD_HHMMSS/best.pth --image your_image.jpg
```

## Directory Structure After Setup

```
eff_sign_detection/
├── tools/                      # Dataset processing scripts
├── train.py                    # Training script
├── evaluate.py                 # Evaluation script
├── demo.py                     # Inference demo
├── requirements.txt            # Dependencies
├── README.md                   # Main documentation
├── SETUP.md                    # This file
├── LICENSE                     # License information
├── results/                    # Generated visualizations & statistics
│   ├── visualizations/
│   └── statistics/
├── experiments/                # Training outputs
│   └── efficientnet_b0_*/
│       ├── best.pth           # Best model checkpoint
│       ├── last.pth           # Latest checkpoint
│       ├── config.json        # Training config
│       └── logs/              # TensorBoard logs
└── samples/                    # Sample images for demo
```

## Next Steps

- Experiment with different EfficientNet variants (B1, B2)
- Try different augmentation strategies
- Integrate with YOLOPX detection pipeline
- Test on real-world traffic sign images
