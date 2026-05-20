#!/usr/bin/env bash
# Oracle RE evaluation: use gold entities as RE input.
# Use this only for debugging NER error propagation.

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-outputs/qwen7b_sprd/final}" \
DATASET_PATH="${DATASET_PATH:-dataset/test.json}" \
OUTPUT_PATH="${OUTPUT_PATH:-outputs/qwen7b_sprd/test_results_oracle_entities.json}" \
PREDICTIONS_PATH="${PREDICTIONS_PATH:-outputs/qwen7b_sprd/test_predictions_oracle_entities.json}" \
USE_GOLD_ENTITIES_FOR_RE=true \
bash "$(dirname "$0")/03_evaluate_sprd.sh"
