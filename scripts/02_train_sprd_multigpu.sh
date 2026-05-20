#!/usr/bin/env bash
# Multi-GPU SPRD training with torchrun.
#
# Examples:
#   NUM_GPUS=4 bash scripts/02_train_sprd_multigpu.sh
#   CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 CONFIG_PATH=configs/qwen7b_sprd.yaml bash scripts/02_train_sprd_multigpu.sh
#   NUM_GPUS=1 USE_TORCHRUN=false bash scripts/02_train_sprd_multigpu.sh

set -euo pipefail
source "$(dirname "$0")/00_setup_env.sh"

CONFIG_PATH="${CONFIG_PATH:-configs/qwen7b_sprd.yaml}"
NUM_GPUS="${NUM_GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-29500}"
USE_TORCHRUN="${USE_TORCHRUN:-true}"

# Optional overrides; empty strings mean "use YAML".
OUTPUT_DIR="${OUTPUT_DIR:-}"
AUGMENTED_PATH="${AUGMENTED_PATH:-}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-}"

EXTRA_ARGS=()
if [[ -n "${OUTPUT_DIR}" ]]; then
  EXTRA_ARGS+=(--output_dir "${OUTPUT_DIR}")
fi
if [[ -n "${AUGMENTED_PATH}" ]]; then
  EXTRA_ARGS+=(--augmented_path "${AUGMENTED_PATH}")
fi
if [[ -n "${DEEPSPEED_CONFIG}" ]]; then
  EXTRA_ARGS+=(--deepspeed_config "${DEEPSPEED_CONFIG}")
fi

echo "[SPRD] Training"
echo "  config:   ${CONFIG_PATH}"
echo "  num_gpus: ${NUM_GPUS}"
echo "  output:   ${OUTPUT_DIR:-<from yaml>}"

if [[ "${USE_TORCHRUN}" == "true" && "${NUM_GPUS}" -gt 1 ]]; then
  torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${MASTER_PORT}" \
    src/train.py \
    --config "${CONFIG_PATH}" \
    "${EXTRA_ARGS[@]}"
else
  python src/train.py \
    --config "${CONFIG_PATH}" \
    "${EXTRA_ARGS[@]}"
fi

echo "[SPRD] Training done"
