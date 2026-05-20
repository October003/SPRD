#!/usr/bin/env bash
# Rationale-free evaluation for SPRD.
#
# Default path evaluates the saved LoRA adapter/base model at outputs/qwen7b_sprd/final.
#
# Examples:
#   bash scripts/03_evaluate_sprd.sh
#   MODEL_PATH=outputs/qwen7b_sprd/final BATCH_SIZE=4 bash scripts/03_evaluate_sprd.sh
#   USE_GOLD_ENTITIES_FOR_RE=true bash scripts/03_evaluate_sprd.sh

set -euo pipefail
source "$(dirname "$0")/00_setup_env.sh"

MODEL_PATH="${MODEL_PATH:-outputs/qwen7b_sprd/final}"
DATASET_PATH="${DATASET_PATH:-dataset/test.json}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/qwen7b_sprd/test_results.json}"
PREDICTIONS_PATH="${PREDICTIONS_PATH:-outputs/qwen7b_sprd/test_predictions.json}"

MODEL_TYPE="${MODEL_TYPE:-causal}"
TASK_TYPE="${TASK_TYPE:-mixed}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-1536}"
MAX_OUTPUT_LENGTH="${MAX_OUTPUT_LENGTH:-512}"
BATCH_SIZE="${BATCH_SIZE:-4}"
DTYPE="${DTYPE:-bf16}"
DEVICE_MAP="${DEVICE_MAP:-}"    # set to auto for very large models
NUM_BEAMS="${NUM_BEAMS:-1}"

PIPELINE_RE="${PIPELINE_RE:-true}"
USE_GOLD_ENTITIES_FOR_RE="${USE_GOLD_ENTITIES_FOR_RE:-false}"

EXTRA_ARGS=()
if [[ "${PIPELINE_RE}" == "true" ]]; then
  EXTRA_ARGS+=(--pipeline_re)
fi
if [[ "${USE_GOLD_ENTITIES_FOR_RE}" == "true" ]]; then
  EXTRA_ARGS+=(--use_gold_entities_for_re)
fi
if [[ -n "${DEVICE_MAP}" ]]; then
  EXTRA_ARGS+=(--device_map "${DEVICE_MAP}")
fi

mkdir -p "$(dirname "${OUTPUT_PATH}")" "$(dirname "${PREDICTIONS_PATH}")"

echo "[SPRD] Evaluation"
echo "  model:    ${MODEL_PATH}"
echo "  dataset:  ${DATASET_PATH}"
echo "  output:   ${OUTPUT_PATH}"
echo "  pipeline: ${PIPELINE_RE}"
echo "  oracle:   ${USE_GOLD_ENTITIES_FOR_RE}"

python src/evaluate.py \
  --model_path "${MODEL_PATH}" \
  --dataset_path "${DATASET_PATH}" \
  --model_type "${MODEL_TYPE}" \
  --task_type "${TASK_TYPE}" \
  --max_input_length "${MAX_INPUT_LENGTH}" \
  --max_output_length "${MAX_OUTPUT_LENGTH}" \
  --batch_size "${BATCH_SIZE}" \
  --dtype "${DTYPE}" \
  --num_beams "${NUM_BEAMS}" \
  --output_path "${OUTPUT_PATH}" \
  --save_predictions_path "${PREDICTIONS_PATH}" \
  "${EXTRA_ARGS[@]}"

echo "[SPRD] Evaluation done: ${OUTPUT_PATH}"
