#!/bin/bash

# EfficientNet Traffic Sign Detection - Setup Script
# This script automates the initial setup process

set -e  # Exit on error

echo "========================================"
echo "EfficientNet Traffic Sign Detection"
echo "Setup Script"
echo "========================================"
echo ""

# Color codes for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo -e "${YELLOW}Warning: conda not found. Please install Anaconda or Miniconda first.${NC}"
    echo "Visit: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo -e "${GREEN}✓${NC} Found Python $PYTHON_VERSION"

# Create conda environment
echo ""
echo "Creating conda environment 'eff_sign_det'..."
if conda env list | grep -q eff_sign_det; then
    echo -e "${YELLOW}Environment 'eff_sign_det' already exists.${NC}"
    read -p "Do you want to remove and recreate it? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        conda env remove -n eff_sign_det -y
        conda create -n eff_sign_det python=3.10 -y
    fi
else
    conda create -n eff_sign_det python=3.10 -y
fi

echo -e "${GREEN}✓${NC} Conda environment created"

# Activate environment (note: this only works in the script context)
echo ""
echo "Activating environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate eff_sign_det

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo -e "${GREEN}✓${NC} Dependencies installed"

# Check PyTorch installation
echo ""
echo "Verifying PyTorch installation..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
    echo -e "${GREEN}✓${NC} CUDA is available"
else
    echo -e "${YELLOW}⚠${NC}  CUDA not available. Training will use CPU (slower)"
fi

# Create necessary directories
echo ""
echo "Creating directory structure..."
mkdir -p samples
mkdir -p results/visualizations
mkdir -p results/statistics
mkdir -p experiments

echo -e "${GREEN}✓${NC} Directory structure created"

# Check for dataset
echo ""
echo "Checking for Mapillary dataset..."
if [ -d "/data/datasets/mapillary-signs" ]; then
    echo -e "${GREEN}✓${NC} Dataset found at /data/datasets/mapillary-signs"
else
    echo -e "${YELLOW}⚠${NC}  Dataset not found at /data/datasets/mapillary-signs"
    echo "Please download the Mapillary Traffic Sign Dataset v2 Fully Annotated"
    echo "Visit: https://www.mapillary.com/dataset/trafficsign"
fi

# Summary
echo ""
echo "========================================"
echo -e "${GREEN}Setup Complete!${NC}"
echo "========================================"
echo ""
echo "Next steps:"
echo "1. Activate the environment:"
echo "   conda activate eff_sign_det"
echo ""
echo "2. If you haven't already, download the Mapillary dataset"
echo ""
echo "3. Generate the patch dataset:"
echo "   python tools/generate_patch_dataset.py"
echo ""
echo "4. Train the model:"
echo "   python train.py"
echo ""
echo "For detailed instructions, see SETUP.md"
echo ""
