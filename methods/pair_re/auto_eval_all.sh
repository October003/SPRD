#!/bin/bash
# 等待所有训练完成后自动启动评估
# 用法: bash methods/pair_re/auto_eval_all.sh

set -e

PYTHON="/data/users/ysj/miniconda3/envs/distill/bin/python"
BASE_MODEL="/data/users/ysj/Code/models/Qwen3-4B-Instruct-2507"
SCHEMA="methods/pair_re/schema_sprd_stage1_simple_v6.json"
TEST_DATA="dataset/test.json"

echo "=========================================="
echo "Auto Evaluation Monitor"
echo "=========================================="
echo "Waiting for training to complete..."
echo ""

# 定义模型路径
declare -A MODELS
MODELS["qwen3_4b_gold_only"]="artifacts/checkpoints/pair_re/stage2_pair_re_gold_only_qwen3_4b"
MODELS["qwen3_4b_gold_plus_evidence"]="artifacts/checkpoints/pair_re/stage2_pair_re_gold_plus_evidence_qwen3_4b"
MODELS["qwen25_7b_gold_plus_evidence"]="artifacts/checkpoints/pair_re/stage2_pair_re_gold_plus_evidence_qwen25_7b"
MODELS["llama32_3b_gold_only"]="artifacts/checkpoints/pair_re/stage2_pair_re_gold_only_llama32_3b"
MODELS["llama32_3b_gold_plus_evidence"]="artifacts/checkpoints/pair_re/stage2_pair_re_gold_plus_evidence_llama32_3b"

# 等待训练完成的函数
wait_for_training() {
    local model_dir=$1
    local model_name=$2

    while true; do
        if [ -f "${model_dir}/final/config.json" ] || [ -f "${model_dir}/final/adapter_config.json" ]; then
            echo "[✓] ${model_name} training completed: ${model_dir}/final"
            return 0
        fi

        # 检查训练进程是否还在运行
        if ! ps aux | grep -q "[t]rain_stage2_pair_re.*${model_name}"; then
            echo "[!] ${model_name} training process not found. Checking model..."
            if [ -f "${model_dir}/final/config.json" ] || [ -f "${model_dir}/final/adapter_config.json" ]; then
                echo "[✓] ${model_name} model exists."
                return 0
            else
                echo "[✗] ${model_name} training failed or model not saved."
                return 1
            fi
        fi
        sleep 60
    done
}

# 合并 LoRA 并评估的函数
merge_and_evaluate() {
    local model_dir=$1
    local model_name=$2
    local gpu=$3
    local base_model=$4

    echo ""
    echo "=========================================="
    echo "Processing ${model_name}"
    echo "=========================================="

    # 检查是否需要合并 LoRA
    if [ -f "${model_dir}/final/adapter_config.json" ]; then
        echo "Merging LoRA adapter..."
        local merged_dir="${model_dir}_merged"

        if [ ! -d "${merged_dir}" ]; then
            CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} -c "
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained('${base_model}', torch_dtype=torch.bfloat16, trust_remote_code=True)
model = PeftModel.from_pretrained(model, '${model_dir}/final')
model = model.merge_and_unload()
model.save_pretrained('${merged_dir}')
print('Merged model saved to: ${merged_dir}')
"
        fi
        model_path="${merged_dir}"
    else
        model_path="${model_dir}/final"
    fi

    # 运行评估
    echo "Running evaluation on GPU ${gpu}..."
    local eval_dir="artifacts/evals/pair_re/eval_${model_name}_vllm"

    CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} methods/pair_re/evaluate_stage2_pair_re_vllm.py \
        --model_path ${model_path} \
        --tokenizer_path ${base_model} \
        --test_path ${TEST_DATA} \
        --schema_path ${SCHEMA} \
        --output_dir ${eval_dir} \
        --dtype half \
        --batch_size 64 \
        --use_chat_template true

    echo "[✓] ${model_name} evaluation complete: ${eval_dir}"
}

# 等待所有训练完成
echo "Waiting for Qwen2.5-7B training..."
wait_for_training "${MODELS[qwen25_7b_gold_plus_evidence]}" "qwen25_7b_gold_plus_evidence"

echo "Waiting for Llama-3.2-3B Gold Only training..."
wait_for_training "${MODELS[llama32_3b_gold_only]}" "llama32_3b_gold_only"

echo "Waiting for Llama-3.2-3B Gold+Evidence training..."
wait_for_training "${MODELS[llama32_3b_gold_plus_evidence]}" "llama32_3b_gold_plus_evidence"

echo ""
echo "=========================================="
echo "All training completed! Starting evaluation..."
echo "=========================================="

# 评估所有模型
# Qwen3-4B 已经在评估中，跳过
# Qwen2.5-7B
merge_and_evaluate "${MODELS[qwen25_7b_gold_plus_evidence]}" "qwen25_7b_gold_plus_evidence" "0" "/data/users/ysj/Code/models/Qwen2.5-7B-Instruct"

# Llama-3.2-3B Gold Only
merge_and_evaluate "${MODELS[llama32_3b_gold_only]}" "llama32_3b_gold_only" "6" "/data/users/ysj/Code/models/Llama-3.2-3B-Instruct"

# Llama-3.2-3B Gold+Evidence
merge_and_evaluate "${MODELS[llama32_3b_gold_plus_evidence]}" "llama32_3b_gold_plus_evidence" "7" "/data/users/ysj/Code/models/Llama-3.2-3B-Instruct"

echo ""
echo "=========================================="
echo "All evaluations complete!"
echo "=========================================="
echo "Results:"
for model_name in "${!MODELS[@]}"; do
    eval_dir="artifacts/evals/pair_re/eval_${model_name}_vllm"
    if [ -d "${eval_dir}" ]; then
        echo "  ${model_name}: ${eval_dir}/test_metrics.json"
    fi
done
