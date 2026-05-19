#!/bin/bash
cd "$(dirname "$0")/.."

# Evaluate a trained model
# Usage: bash scripts/evaluate.sh <model_path> <task_type>

MODEL_PATH="${1:-output/step_by_step/final}"
TASK_TYPE="${2:-ner}"

python src/evaluate.py \
    --model_path "$MODEL_PATH" \
    --dataset_path dataset/test.json \
    --task_type "$TASK_TYPE" \
    --output_path "${MODEL_PATH}/eval_results.json"
