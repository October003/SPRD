#!/usr/bin/env bash
# Full SPRD pipeline: augment -> train -> evaluate.
#
# Examples:
#   NUM_GPUS=4 bash scripts/05_run_full_sprd.sh
#   RUN_AUGMENT=false NUM_GPUS=4 bash scripts/05_run_full_sprd.sh
#   RUN_ORACLE_EVAL=true bash scripts/05_run_full_sprd.sh

set -euo pipefail
source "$(dirname "$0")/00_setup_env.sh"

RUN_AUGMENT="${RUN_AUGMENT:-true}"
RUN_TRAIN="${RUN_TRAIN:-true}"
RUN_EVAL="${RUN_EVAL:-true}"
RUN_ORACLE_EVAL="${RUN_ORACLE_EVAL:-false}"

CONFIG_PATH="${CONFIG_PATH:-configs/qwen7b_sprd.yaml}"
AUGMENTED_PATH="${AUGMENTED_PATH:-dataset/train_sprd_augmented.json}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/qwen7b_sprd}"

if [[ "${RUN_AUGMENT}" == "true" ]]; then
  OUTPUT_PATH="${AUGMENTED_PATH}" bash scripts/01_augment_sprd.sh
fi

if [[ "${RUN_TRAIN}" == "true" ]]; then
  CONFIG_PATH="${CONFIG_PATH}" \
  AUGMENTED_PATH="${AUGMENTED_PATH}" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  bash scripts/02_train_sprd_multigpu.sh
fi

if [[ "${RUN_EVAL}" == "true" ]]; then
  MODEL_PATH="${OUTPUT_DIR}/final" \
  OUTPUT_PATH="${OUTPUT_DIR}/test_results.json" \
  PREDICTIONS_PATH="${OUTPUT_DIR}/test_predictions.json" \
  bash scripts/03_evaluate_sprd.sh
fi

if [[ "${RUN_ORACLE_EVAL}" == "true" ]]; then
  MODEL_PATH="${OUTPUT_DIR}/final" \
  OUTPUT_PATH="${OUTPUT_DIR}/test_results_oracle_entities.json" \
  PREDICTIONS_PATH="${OUTPUT_DIR}/test_predictions_oracle_entities.json" \
  bash scripts/04_evaluate_sprd_oracle_re.sh
fi

echo "[SPRD] Full pipeline completed."
