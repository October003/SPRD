#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
MODEL_NAME="${MODEL_NAME:-/public/home/huzhiwei/Code/model_weights/flan_t5_base}"
OUTPUT_DIR="${OUTPUT_DIR:-output/combined}"
DATASET_DIR="${DATASET_DIR:-dataset}"
AUGMENTED_PATH="${AUGMENTED_PATH:-dataset/train_augmented.json}"

torchrun --nproc_per_node="$NPROC_PER_NODE" --master_port="$MASTER_PORT" src/train.py \
    --config configs/default.yaml \
    --mode combined \
    --model_name "$MODEL_NAME" \
    --dataset_dir "$DATASET_DIR" \
    --augmented_path "$AUGMENTED_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --alpha 0.5 \
    --beta 0.2 \
    --gamma 0.3
