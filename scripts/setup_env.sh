#!/bin/bash
# Setup script for UIE-Distillation conda environment

set -e

echo "========================================"
echo "UIE-Distillation Environment Setup"
echo "========================================"

# Check if conda is available
CONDA_CMD="conda"
if ! command -v conda &> /dev/null; then
    echo "Conda not found in PATH. Trying default location..."
    CONDA_CMD="D:/miniconda3/condabin/conda.bat"
fi

# Create conda environment
echo ""
echo "[1/3] Creating conda environment 'uie-distill' with Python 3.10..."
$CONDA_CMD create -n uie-distill python=3.10 -y

# Install PyTorch with CUDA 12.1
echo ""
echo "[2/3] Installing PyTorch with CUDA 12.1..."
$CONDA_CMD run -n uie-distill pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
echo ""
echo "[3/3] Installing other dependencies..."
$CONDA_CMD run -n uie-distill pip install transformers datasets peft accelerate sentencepiece protobuf openai pyyaml tqdm rouge-score nltk

echo ""
echo "========================================"
echo "Setup complete!"
echo "Activate the environment with:"
echo "  conda activate uie-distill"
echo "========================================"

