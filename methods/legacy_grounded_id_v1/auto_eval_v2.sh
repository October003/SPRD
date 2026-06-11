#!/bin/bash
# Auto-evaluate after v2 training completes
set -e

cd /data/users/ysj/Code/Distill
source /data/users/ysj/miniconda3/bin/activate uie-distill
export PYTHONPATH=scripts:$PYTHONPATH

echo "[$(date)] Waiting for v2 training to complete..."

# Wait for Gold Only training
while ps aux | grep -v grep | grep "train.py.*stage2_v2_gold_only" > /dev/null 2>&1; do
    sleep 30
done
echo "[$(date)] Gold Only v2 training completed!"

# Wait for Gold+Evidence training
while ps aux | grep -v grep | grep "train.py.*stage2_v2_gold_plus_evidence" > /dev/null 2>&1; do
    sleep 30
done
echo "[$(date)] Gold+Evidence v2 training completed!"

echo "[$(date)] Starting evaluation..."

# Evaluate Gold Only
echo "[$(date)] Evaluating Gold Only model..."
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
  --standalone \
  --nproc_per_node=4 \
  methods/legacy_grounded_id_v1/evaluate.py \
  --model_path artifacts/checkpoints/legacy_grounded_id_v1/stage2_v2_gold_only/final \
  --test_path dataset/test.json \
  --schema_path methods/legacy_grounded_id_v1/schema_sprd_simple.json \
  --output_dir artifacts/evals/legacy_grounded_id_v1/eval_stage2_v2_gold_only_dp4 \
  --batch_size 8 \
  --max_input_length 2048 \
  --max_new_tokens 512 \
  --dtype bf16 \
  --use_chat_template true \
  --distributed_backend nccl

echo "[$(date)] Gold Only evaluation completed!"

# Evaluate Gold+Evidence
echo "[$(date)] Evaluating Gold+Evidence model..."
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun \
  --standalone \
  --master_port=29501 \
  --nproc_per_node=4 \
  methods/legacy_grounded_id_v1/evaluate.py \
  --model_path artifacts/checkpoints/legacy_grounded_id_v1/stage2_v2_gold_plus_evidence/final \
  --test_path dataset/test.json \
  --schema_path methods/legacy_grounded_id_v1/schema_sprd_simple.json \
  --output_dir artifacts/evals/legacy_grounded_id_v1/eval_stage2_v2_gold_plus_evidence_dp4 \
  --batch_size 8 \
  --max_input_length 2048 \
  --max_new_tokens 512 \
  --dtype bf16 \
  --use_chat_template true \
  --distributed_backend nccl

echo "[$(date)] Gold+Evidence evaluation completed!"

echo "=========================================="
echo "All v2 evaluations completed!"
echo "=========================================="
echo ""
echo "Gold Only metrics:"
cat artifacts/evals/legacy_grounded_id_v1/eval_stage2_v2_gold_only_dp4/test_metrics.json 2>/dev/null || echo "Not found"
echo ""
echo "Gold+Evidence metrics:"
cat artifacts/evals/legacy_grounded_id_v1/eval_stage2_v2_gold_plus_evidence_dp4/test_metrics.json 2>/dev/null || echo "Not found"
