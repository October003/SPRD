#!/usr/bin/env bash
# Multi-GPU / multi-node SPRD training with torchrun.
#
# Single-node examples:
#   NUM_GPUS=4 bash scripts/02_train_sprd_multigpu.sh
#   CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 CONFIG_PATH=configs/qwen7b_sprd.yaml bash scripts/02_train_sprd_multigpu.sh
#   NUM_GPUS=1 USE_TORCHRUN=false bash scripts/02_train_sprd_multigpu.sh
#
# Multi-node examples:
#   # node 0
#   NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.1 NUM_GPUS=4 bash scripts/02_train_sprd_multigpu.sh
#   # node 1
#   NNODES=2 NODE_RANK=1 MASTER_ADDR=10.0.0.1 NUM_GPUS=4 bash scripts/02_train_sprd_multigpu.sh

set -euo pipefail
source "$(dirname "$0")/00_setup_env.sh"

CONFIG_PATH="${CONFIG_PATH:-configs/qwen7b_sprd.yaml}"
NUM_GPUS="${NUM_GPUS:-4}"
USE_TORCHRUN="${USE_TORCHRUN:-true}"

NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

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
echo "  config:      ${CONFIG_PATH}"
echo "  nnodes:      ${NNODES}"
echo "  node_rank:   ${NODE_RANK}"
echo "  num_gpus:    ${NUM_GPUS}"
echo "  master_addr: ${MASTER_ADDR}"
echo "  master_port: ${MASTER_PORT}"
echo "  output:      ${OUTPUT_DIR:-<from yaml>}"

if [[ "${USE_TORCHRUN}" == "true" && ( "${NUM_GPUS}" -gt 1 || "${NNODES}" -gt 1 ) ]]; then
  TORCHRUN_ARGS=(--nnodes="${NNODES}" --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}")

  if [[ "${NNODES}" -eq 1 ]]; then
    TORCHRUN_ARGS=(--standalone "${TORCHRUN_ARGS[@]}")
  else
    TORCHRUN_ARGS+=(--node_rank="${NODE_RANK}" --master_addr="${MASTER_ADDR}")
  fi

  torchrun "${TORCHRUN_ARGS[@]}" \
    src/train.py \
    --config "${CONFIG_PATH}" \
    "${EXTRA_ARGS[@]}"
else
  python src/train.py \
    --config "${CONFIG_PATH}" \
    "${EXTRA_ARGS[@]}"
fi

echo "[SPRD] Training done"
