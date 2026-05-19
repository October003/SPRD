#!/bin/bash
# Run all baselines for DistillVeri experiments

set -e

OUTPUT_DIR="output_baselines"
mkdir -p $OUTPUT_DIR

echo "=========================================="
echo "Running Baselines for DistillVeri"
echo "=========================================="

# 1. BERT-CRF NER
echo ""
echo "[1/4] BERT-CRF NER Baseline"
echo "------------------------------------------"
python -m src.baselines.bert_crf_ner \
    --model_name bert-base-uncased \
    --epochs 20 \
    --lr 5e-5 \
    --batch_size 16 \
    --output_dir $OUTPUT_DIR

# 2. RoBERTa-CRF NER
echo ""
echo "[2/4] RoBERTa-CRF NER Baseline"
echo "------------------------------------------"
python -m src.baselines.bert_crf_ner \
    --model_name roberta-base \
    --epochs 20 \
    --lr 5e-5 \
    --batch_size 16 \
    --output_dir $OUTPUT_DIR

# 3. CasRel RE
echo ""
echo "[3/4] CasRel RE Baseline"
echo "------------------------------------------"
python -m src.baselines.casrel_re \
    --model_name bert-base-uncased \
    --epochs 20 \
    --lr 5e-5 \
    --batch_size 8 \
    --output_dir $OUTPUT_DIR

# 4. LLM Zero-shot (requires API key)
echo ""
echo "[4/4] LLM Zero-shot Baseline"
echo "------------------------------------------"
if [ -n "$DEEPSEEK_API_KEY" ]; then
    python -m src.baselines.llm_baseline \
        --task ner \
        --mode zero_shot \
        --output_dir $OUTPUT_DIR

    python -m src.baselines.llm_baseline \
        --task re \
        --mode zero_shot \
        --output_dir $OUTPUT_DIR
else
    echo "Skipping LLM baseline (DEEPSEEK_API_KEY not set)"
fi

echo ""
echo "=========================================="
echo "All baselines completed!"
echo "Results saved to $OUTPUT_DIR/"
echo "=========================================="
