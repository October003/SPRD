#!/bin/bash
# 等待 4B 评估完成后启动 Qwen3-4B 训练
set -e

PYTHON="/data/users/ysj/miniconda3/envs/distill/bin/python"
TORCHRUN="/data/users/ysj/miniconda3/envs/distill/bin/torchrun"

echo "=========================================="
echo "等待 4B 评估完成..."
echo "=========================================="

# 等待 Gold Only 评估完成
while true; do
    if [ -f "artifacts/evals/pair_re/eval_stage2_pair_re_gold_only_qwen3_4b_vllm/test_metrics.json" ]; then
        echo "[✓] Gold Only 评估完成"
        break
    fi
    if ! ps aux | grep -q "[e]valuate_stage2_pair_re_vllm.*gold_only"; then
        echo "[!] Gold Only 评估进程结束"
        break
    fi
    sleep 30
done

# 等待 Gold+Evidence 评估完成
while true; do
    if [ -f "artifacts/evals/pair_re/eval_stage2_pair_re_gold_plus_evidence_qwen3_4b_vllm/test_metrics.json" ]; then
        echo "[✓] Gold+Evidence 评估完成"
        break
    fi
    if ! ps aux | grep -q "[e]valuate_stage2_pair_re_vllm.*gold_plus_evidence"; then
        echo "[!] Gold+Evidence 评估进程结束"
        break
    fi
    sleep 30
done

echo ""
echo "=========================================="
echo "启动 Qwen3-4B 训练"
echo "=========================================="

# Gold Only 训练 - GPU 2
echo "启动 Gold Only 训练 (GPU 2)..."
CUDA_VISIBLE_DEVICES=2 ${TORCHRUN} \
    --master_port=29508 \
    --nproc_per_node=1 \
    methods/pair_re/train_stage2_pair_re.py \
    --config methods/pair_re/configs/pair_re_gold_only_qwen3_4b.yaml \
    --model_name /data/users/ysj/Code/models/Qwen3-4B-Instruct-2507 \
    --num_epochs 3 &

# Gold+Evidence 训练 - GPU 3
echo "启动 Gold+Evidence 训练 (GPU 3)..."
CUDA_VISIBLE_DEVICES=3 ${TORCHRUN} \
    --master_port=29509 \
    --nproc_per_node=1 \
    methods/pair_re/train_stage2_pair_re.py \
    --config methods/pair_re/configs/pair_re_gold_plus_evidence_qwen3_4b.yaml \
    --model_name /data/users/ysj/Code/models/Qwen3-4B-Instruct-2507 \
    --num_epochs 3 &

echo "Qwen3-4B 训练已启动：Gold Only (GPU 2) + Gold+Evidence (GPU 3)"
wait
