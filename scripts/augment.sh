#!/bin/bash
cd "$(dirname "$0")/.."

# Data augmentation with DeepSeek API
# Set DEEPSEEK_API_KEY environment variable before running

export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-your-api-key-here}"

# Augment train set
python src/augment_data.py \
    --dataset_path dataset/train.json \
    --output_path dataset/train_augmented.json \
    --model deepseek-chat \
    --temperature 0.8 \
    --consistency_mode exact \
    --batch_size 10
