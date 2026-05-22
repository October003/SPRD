#!/usr/bin/env bash
# Generate SPRD augmented data: Module A/B/C/D.
#
# Examples:
#   bash scripts/01_augment_sprd.sh
#   MODE=multi_teacher TEACHERS_CONFIG=configs/teachers.yaml bash scripts/01_augment_sprd.sh
#   MODE=single_teacher DEEPSEEK_API_KEY=xxx bash scripts/01_augment_sprd.sh

set -euo pipefail
source "$(dirname "$0")/00_setup_env.sh"

DATASET_PATH="${DATASET_PATH:-dataset/train.json}"
OUTPUT_PATH="${OUTPUT_PATH:-dataset/train_sprd_augmented.json}"
SCHEMA_CONFIG="${SCHEMA_CONFIG:-configs/schema.yaml}"
TEACHERS_CONFIG="${TEACHERS_CONFIG:-configs/teachers.yaml}"

MODE="${MODE:-multi_teacher}"   # multi_teacher | multi_sample | single_teacher
BATCH_SIZE="${BATCH_SIZE:-10}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RESUME="${RESUME:-true}"
SEED="${SEED:-42}"

# Single-teacher fallback settings.
MODEL="${MODEL:-deepseek-v3.2}"
BASE_URL="${BASE_URL:-https://api3.wlai.vip/v1}"
TEMPERATURE="${TEMPERATURE:-0.8}"

echo "[SPRD] Augmentation"
echo "  dataset: ${DATASET_PATH}"
echo "  output:  ${OUTPUT_PATH}"
echo "  schema:  ${SCHEMA_CONFIG}"
echo "  mode:    ${MODE}"
echo "  workers: ${NUM_WORKERS}"

if [[ "${MODE}" == "single_teacher" ]]; then
  python src/augment_sprd.py \
    --dataset_path "${DATASET_PATH}" \
    --output_path "${OUTPUT_PATH}" \
    --mode single_teacher \
    --api_key "${DEEPSEEK_API_KEY:-}" \
    --base_url "${BASE_URL}" \
    --model "${MODEL}" \
    --temperature "${TEMPERATURE}" \
    --batch_size "${BATCH_SIZE}" \
    --num_workers "${NUM_WORKERS}" \
    --resume "${RESUME}" \
    --config "${SCHEMA_CONFIG}" \
    --seed "${SEED}"
else
  python src/augment_sprd.py \
    --dataset_path "${DATASET_PATH}" \
    --output_path "${OUTPUT_PATH}" \
    --mode "${MODE}" \
    --teachers_config "${TEACHERS_CONFIG}" \
    --batch_size "${BATCH_SIZE}" \
    --num_workers "${NUM_WORKERS}" \
    --resume "${RESUME}" \
    --config "${SCHEMA_CONFIG}" \
    --seed "${SEED}"
fi

echo "[SPRD] Augmentation done: ${OUTPUT_PATH}"
