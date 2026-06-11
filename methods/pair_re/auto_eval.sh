#!/bin/bash
# 等待 Pair-RE 训练完成后自动启动评估
# 用法: bash methods/pair_re/auto_eval.sh

set -e

CONDA_ENV="/data/users/ysj/miniconda3/envs/distill/bin"
PYTHON="${CONDA_ENV}/python"
TORCHRUN="${CONDA_ENV}/torchrun"

MODEL_DIR_1="artifacts/checkpoints/pair_re/stage2_pair_re_gold_only"
MODEL_DIR_2="artifacts/checkpoints/pair_re/stage2_pair_re_gold_plus_evidence"

EVAL_DIR_1="artifacts/evals/pair_re/eval_stage2_pair_re_gold_only_dp4"
EVAL_DIR_2="artifacts/evals/pair_re/eval_stage2_pair_re_gold_plus_evidence_dp4"

SCHEMA="methods/pair_re/schema_sprd_stage1_simple_v6.json"
TEST_DATA="dataset/test.json"

echo "=========================================="
echo "Pair-RE Auto Evaluation Monitor"
echo "=========================================="
echo "Waiting for training to complete..."
echo ""

# 等待 Gold Only 训练完成
while true; do
    if [ -f "${MODEL_DIR_1}/final/config.json" ]; then
        echo "[✓] Gold Only training completed: ${MODEL_DIR_1}/final"
        break
    fi
    # 检查训练进程是否还在运行
    if ! ps aux | grep -q "[t]rain_stage2_pair_re.*gold_only"; then
        echo "[!] Gold Only training process not found. Checking model..."
        if [ -f "${MODEL_DIR_1}/final/config.json" ]; then
            echo "[✓] Gold Only model exists."
            break
        else
            echo "[✗] Gold Only training failed or model not saved."
            break
        fi
    fi
    sleep 30
done

echo ""

# 等待 Gold+Evidence 训练完成
while true; do
    if [ -f "${MODEL_DIR_2}/final/config.json" ]; then
        echo "[✓] Gold+Evidence training completed: ${MODEL_DIR_2}/final"
        break
    fi
    if ! ps aux | grep -q "[t]rain_stage2_pair_re.*gold_plus"; then
        echo "[!] Gold+Evidence training process not found. Checking model..."
        if [ -f "${MODEL_DIR_2}/final/config.json" ]; then
            echo "[✓] Gold+Evidence model exists."
            break
        else
            echo "[✗] Gold+Evidence training failed or model not saved."
            break
        fi
    fi
    sleep 30
done

echo ""
echo "=========================================="
echo "Starting Evaluation"
echo "=========================================="

# 评估 Gold Only
if [ -f "${MODEL_DIR_1}/final/config.json" ]; then
    echo ""
    echo "[1/2] Evaluating Gold Only on 4 GPUs..."
    CUDA_VISIBLE_DEVICES=0,1,2,3 ${TORCHRUN} \
        --standalone \
        --nproc_per_node=4 \
        methods/pair_re/evaluate_stage2_pair_re.py \
        --model_path ${MODEL_DIR_1}/final \
        --test_path ${TEST_DATA} \
        --schema_path ${SCHEMA} \
        --output_dir ${EVAL_DIR_1} \
        --model_type causal \
        --batch_size 8 \
        --max_input_length 2048 \
        --ner_max_new_tokens 512 \
        --re_max_new_tokens 32 \
        --dtype bf16 \
        --use_chat_template true \
        --distributed_backend nccl 2>&1 | tee ${EVAL_DIR_1}/auto_eval.log

    echo "[✓] Gold Only evaluation complete: ${EVAL_DIR_1}"
else
    echo "[✗] Skipping Gold Only evaluation (model not found)"
fi

# 评估 Gold+Evidence
if [ -f "${MODEL_DIR_2}/final/config.json" ]; then
    echo ""
    echo "[2/2] Evaluating Gold+Evidence on 4 GPUs..."
    CUDA_VISIBLE_DEVICES=4,5,6,7 ${TORCHRUN} \
        --standalone \
        --nproc_per_node=4 \
        methods/pair_re/evaluate_stage2_pair_re.py \
        --model_path ${MODEL_DIR_2}/final \
        --test_path ${TEST_DATA} \
        --schema_path ${SCHEMA} \
        --output_dir ${EVAL_DIR_2} \
        --model_type causal \
        --batch_size 8 \
        --max_input_length 2048 \
        --ner_max_new_tokens 512 \
        --re_max_new_tokens 32 \
        --dtype bf16 \
        --use_chat_template true \
        --distributed_backend nccl 2>&1 | tee ${EVAL_DIR_2}/auto_eval.log

    echo "[✓] Gold+Evidence evaluation complete: ${EVAL_DIR_2}"
else
    echo "[✗] Skipping Gold+Evidence evaluation (model not found)"
fi

echo ""
echo "=========================================="
echo "All Done!"
echo "=========================================="
echo "Results:"
if [ -d "${EVAL_DIR_1}" ]; then
    echo "  Gold Only:      ${EVAL_DIR_1}/test_metrics.json"
fi
if [ -d "${EVAL_DIR_2}" ]; then
    echo "  Gold+Evidence:  ${EVAL_DIR_2}/test_metrics.json"
fi
