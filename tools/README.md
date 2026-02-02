# Dataset Tools

Tools for exploring and preparing the Mapillary Traffic Sign Dataset (MTSD) for EfficientNet training.

## Scripts

### 1. explore_mapillary.py

Explores the MTSD dataset and generates comprehensive statistics and visualizations.

**Usage:**
```bash
python tools/explore_mapillary.py
```

**Outputs:**
- `results/visualizations/mapillary_dataset_analysis.png` - Statistical plots
- `results/visualizations/mapillary_sample_patches.png` - Sample images with bboxes
- `results/statistics/train_statistics.json` - Training set statistics
- `results/statistics/val_statistics.json` - Validation set statistics
- `results/statistics/test_statistics.json` - Test set statistics

### 2. create_class_mapping.py

Maps MTSD classes to the required traffic sign categories and provides recommendations.

**Usage:**
```bash
python tools/create_class_mapping.py
```

**Outputs:**
- `results/statistics/class_mapping.json` - Category mapping configuration
- Console output with detailed statistics and recommendations

**Key Analysis:**
- Maps 401 MTSD classes to 15 required categories
- Speed limit breakdown (OCR vs flat classification decision)
- Identifies under-represented classes
- Suggests additional useful signs

### 3. generate_patch_dataset.py

Generates the training dataset by extracting 1.2x expanded crops around bounding boxes.

**Usage:**
```bash
# Basic usage
python tools/generate_patch_dataset.py

# With custom parameters
python tools/generate_patch_dataset.py --expansion 1.3 --patch-size 224 --skip-ambiguous
```

**Parameters:**
- `--expansion`: Bbox expansion factor (default: 1.2)
- `--patch-size`: Output patch size (default: 128)
- `--skip-ambiguous`: Skip ambiguous annotations (default: True)

**Outputs:**
```
/data/datasets/mtsd_patches_128/
├── train/
│   ├── stop/
│   ├── yield/
│   ├── do_not_enter/
│   ├── pedestrian_crossing/
│   ├── railroad_crossing/
│   ├── detour/
│   ├── roadwork/
│   ├── turn_right_only/
│   ├── turn_left_only/
│   ├── go_straight_only/
│   ├── speed_limit/
│   ├── no_left_turn/
│   ├── no_u_turn/
│   ├── no_right_turn/
│   └── no_straight/
├── val/
│   └── [same structure as train]
├── dataset_metadata.json
└── class_weights.json
```

**Features:**
- 1.2x expansion around bboxes to capture full sign context
- Resize to 128x128 with aspect ratio preservation and padding
- Skips ambiguous/occluded signs
- Computes class weights for training
- Generates detailed statistics

## Workflow

### Step 1: Explore Dataset
```bash
python tools/explore_mapillary.py
```
Review the generated visualizations and statistics.

### Step 2: Analyze Class Mapping
```bash
python tools/create_class_mapping.py
```
Review the category mapping and statistics. Check `results/CLASS_MAPPING_SUMMARY.md` for detailed analysis.

### Step 3: Generate Patch Dataset
```bash
python tools/generate_patch_dataset.py
```
This will create the organized dataset at `/data/datasets/mtsd_patches_128/`.

### Step 4: Train Classifier
(Coming next - training script for EfficientNet)

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```

Required packages:
- numpy
- matplotlib
- seaborn
- Pillow
- tqdm
- opencv-python

## Dataset Location

- **MTSD Source**: `/data/datasets/mapillary-signs/`
- **Generated Patches**: `/data/datasets/mtsd_patches_128/`
- **Results**: `results/`

## Notes

- Test split has no annotations (competition holdout set)
- 118,782 objects labeled as "other-sign" are not used
- Class imbalance is significant - use class weighting
- "detour" class has only 14 instances - consider dropping
- Speed limits: 22 different values - OCR recommended
