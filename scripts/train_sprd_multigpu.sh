#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   NUM_GPUS=4 bash scripts/train_sprd_multigpu.sh
#   CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 bash scripts/train_sprd_multigpu.sh

NUM_GPUS="${NUM_GPUS:-4}"
CONFIG_PATH="${CONFIG_PATH:-configs/qwen7b_sprd.yaml}"
MASTER_PORT="${MASTER_PORT:-29500}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# Workstation default: disable IB if you are not on an InfiniBand cluster.
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="${NUM_GPUS}" \
  --master_port="${MASTER_PORT}" \
  src/train.py \
  --config "${CONFIG_PATH}"
