# MCBIE

MCBIE is a low-resource minor crop breeding information extraction project. The current system uses one instruction-tuned LLM with LoRA adapters to perform NER, pair-level relation extraction, evidence generation, and false-positive preference filtering.

中文概括：本项目面向杂粮育种文本，抽取 12 类实体和 6 类关系。当前主线不是端到端直接生成所有关系，而是先抽实体，再枚举实体对做关系分类，并用 verified evidence 和 mined false positives 改善关系边界。

---

## Contents

- [Current Mainline](#current-mainline)
- [Environment](#environment)
- [Data And Tasks](#data-and-tasks)
- [Method](#method)
- [Experiments](#experiments)
- [How To Run](#how-to-run)
- [Project Structure](#project-structure)
- [Repository Migration](#repository-migration)
- [Related Work](#related-work)

---

## Current Mainline

### Problem

The main bottleneck is relation extraction precision. Recent evidence-enhanced models have high relation recall, but they over-predict positive relations and produce many false positives.

### Current Experimental Chain

| ID | Purpose | Data | Model | Status |
|---|---|---|---|---|
| E4 | Test latest MIMO v3 evidence training | `mimo_v3` + gold labels | Qwen3-4B | Done |
| E5 | Fix E4 over-prediction with mined false-positive label preference | E4-mined FP pairs | Qwen3-4B continued from E4 | Done |

The logic is:

```text
E4: MIMO v3 evidence training
    -> high recall, low precision
    -> diagnosis: relation boundary is too loose

E5: mine E4 false positives on train
    -> chosen = NO_RELATION or gold relation
    -> rejected = E4 wrong positive relation
    -> continue training from E4
    -> expected effect: higher precision and higher RE F1
```

This is a targeted ablation, not random model searching.

### Current Validation Result

Current main comparison uses `dataset/val.json` as the validation set. E5 is the same MIMO v3 model continued with mined false-positive label preferences.

| Experiment | Entity P/R/F1 | Oracle RE P/R/F1 | End-to-End RE P/R/F1 | Oracle Positive Predictions | E2E Positive Predictions |
|---|---:|---:|---:|---:|---:|
| E4: MIMO v3 Gold + Evidence | 65.56 / 65.06 / 65.31 | 23.90 / 82.31 / 37.04 | 10.63 / 31.69 / 15.93 | 3640 | 3150 |
| E5: E4 + FP Preference | 66.67 / 65.10 / 65.87 | 28.25 / 79.85 / 41.73 | 13.65 / 33.40 / 19.38 | 2988 | 2586 |

Interpretation:

- E4 has high Oracle RE recall but low precision, meaning it over-predicts positive relations.
- E5 reduces positive relation predictions from 3640 to 2988 in Oracle Pair-RE.
- E5 improves Oracle RE F1 from 37.04 to 41.73 and End-to-End RE F1 from 15.93 to 19.38.
- Entity F1 is stable, so the RE filtering stage does not obviously damage NER.

---

## Environment

### Hardware

| Item | Setting |
|---|---|
| GPU | Tesla V100-PCIE-32GB |
| Typical training | 4-8 GPUs |
| Precision | fp16 / half |
| Note | V100 does not support bf16 efficiently |

### Software

| Package | Version |
|---|---|
| Python | 3.10 |
| PyTorch | 2.5.1+cu121 |
| Transformers | 4.57.6 |
| PEFT | 0.19.1 |
| vLLM | 0.7.3 |

Install:

```bash
conda create -n distill python=3.10 -y
conda activate distill

pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121

pip install transformers==4.57.6 peft==0.19.1 datasets accelerate pyyaml
pip install vllm==0.7.3 scipy scikit-learn
```

Main local base model:

```text
/data/users/ysj/Code/models/Qwen3-4B-Instruct-2507
```

---

## Data And Tasks

### Raw Data

```text
dataset/train.json
dataset/val.json
dataset/test.json
```

Each sample contains text, entity annotations, and relation annotations.

### Entity Types

| Label | Meaning |
|---|---|
| `CROP` | crop species |
| `VAR` | variety, material, line, germplasm |
| `TRT` | trait, phenotype, index |
| `GST` | growth or developmental stage |
| `GENE` | gene, allele, transcript, gene family |
| `QTL` | quantitative trait locus |
| `MRK` | molecular marker, SNP, SSR, InDel |
| `CHR` | chromosome or linkage group |
| `BM` | breeding or genetic analysis method |
| `CROSS` | cross combination |
| `ABS` | abiotic stress |
| `BIS` | biotic stress |

### Relation Types

| Label | Meaning | Common Pattern |
|---|---|---|
| `CON` | contains / belongs-to / alias / category | `CROP-CON-VAR`, `GENE-CON-GENE` |
| `USE` | uses / adopts / utilizes | `BM-USE-QTL`, `VAR-USE-BM` |
| `HAS` | has / carries / exhibits | `VAR-HAS-TRT`, `CROP-HAS-TRT` |
| `AFF` | affects / regulates / associated with | `GENE-AFF-TRT`, `ABS-AFF-TRT` |
| `OCI` | occurs in / observed during | `TRT-OCI-GST`, `GENE-OCI-GST` |
| `LOI` | located in / mapped to / linked to | `QTL-LOI-CHR`, `MRK-LOI-QTL` |

### Pair-RE Protocol

The current main protocol uses two-stage inference:

```text
text
  -> NER prediction
  -> enumerate ordered entity pairs
  -> classify each pair into 6 relation labels or NO_RELATION
  -> keep non-NO_RELATION pairs
```

Evaluation has two relation settings:

| Setting | Entity Source | Meaning |
|---|---|---|
| Oracle Pair-RE | gold entities | Measures relation classification only |
| End-to-End Pair-RE | predicted entities | Measures full IE pipeline |

---

## Method

### Components

| Component | Full Name | Role |
|---|---|---|
| SCDC | Schema-Constrained Data Construction | Converts gold annotations into NER, full-pair RE, evidence, and preference instances |
| VEKG | Verified Extraction Knowledge Generation | Generates entity and relation evidence from `text + gold label` |
| Quality Gate | Evidence filtering | Keeps only usable evidence for auxiliary loss |
| FPPO | False-Positive Preference Optimization | Mines real false positives and trains the model to reject them |

### Training Objective

Base evidence-enhanced SFT:

```text
L = L_gold + lambda_evidence * mask_aux * L_evidence
```

Preference filtering:

```text
L_total = L_sft + lambda_pref * L_pref
L_pref = -log sigmoid(beta * [logP(chosen | x) - logP(rejected | x)])
```

For a false positive pair:

```text
chosen   = {"label": "NO_RELATION"}
rejected = model's wrong positive relation
```

For a positive relation label confusion:

```text
chosen   = gold relation
rejected = model's wrong positive relation
```

### Why Two-Stage Filtering?

Two-stage filtering means:

1. Train a normal extractor first.
2. Use it to expose its own false positive relation predictions.
3. Convert these errors into `chosen/rejected` preference pairs.
4. Continue training so the model learns a sharper boundary between real relations and tempting false positives.

It is not a separate deployed model by default. It is a second training stage that improves the same Pair-RE model.

---

## Experiments

Validation and held-out test results are kept separate. Current experimental decisions use `dataset/val.json`; `dataset/test.json` is reserved for held-out reporting.

### Current Pair-RE Validation Results

These results use `dataset/val.json`.

| Experiment | Method | Entity F1 | Oracle RE P/R/F1 | End-to-End RE P/R/F1 | Oracle Positive Predictions | E2E Positive Predictions |
|---|---|---:|---:|---:|---:|---:|
| E4 | MIMO v3 Gold + Evidence | 65.31 | 23.90 / 82.31 / 37.04 | 10.63 / 31.69 / 15.93 | 3640 | 3150 |
| E5 | E4 + mined false-positive label preference | 65.87 | 28.25 / 79.85 / 41.73 | 13.65 / 33.40 / 19.38 | 2988 | 2586 |

### Held-Out Pair-RE Test Results

These results use `dataset/test.json`. Do not directly mix these numbers with the validation table above when deciding current experiments.

| Experiment | Method | Entity F1 | Oracle RE F1 | End-to-End RE F1 |
|---|---|---:|---:|---:|
| Qwen2.5-1.5B Gold Only | Pair-RE | 49.40 | 24.50 | 8.26 |
| Qwen2.5-1.5B Gold + Evidence | Pair-RE + evidence | 51.40 | 25.34 | 9.34 |
| Qwen3-4B Gold Only | Pair-RE | 44.86 | 20.44 | 6.19 |
| Qwen3-4B Gold + Evidence | Pair-RE + verified evidence | 66.23 | 35.52 | 17.26 |
| Qwen2.5-7B Gold Only | Pair-RE | 59.64 | 29.93 | 12.95 |
| Qwen2.5-7B Gold + Evidence | Pair-RE + evidence | 61.95 | 30.28 | 14.30 |
| Qwen2.5-3B Gold Only | Pair-RE | 63.12 | 36.77 | 18.23 |
| Qwen2.5-3B Gold + Evidence | Pair-RE + evidence | 64.50 | 36.63 | 18.37 |
| Llama-3.2-3B Gold Only | Pair-RE | 60.94 | 38.51 | 16.98 |
| Llama-3.2-3B Gold + Evidence | Pair-RE + evidence | 63.59 | 36.94 | 18.42 |
| E3 | Qwen3-4B Gold + Evidence + FP Preference | 66.16 | 40.42 | 20.63 |
| E4 | Qwen3-4B MIMO v3 Gold + Evidence | 63.99 | 34.98 | 15.69 |

Held-out precision / recall diagnostics:

| Experiment | Method | Oracle P/R/F1 | End-to-End P/R/F1 | Oracle Positive Predictions | E2E Positive Predictions |
|---|---|---:|---:|---:|---:|
| B2 | Pair-RE + verified evidence | 23.43 / 73.40 / 35.52 | 11.76 / 32.41 / 17.26 | 4747 | 4176 |
| D0 | B2 continue 1 epoch, no contrastive | 24.17 / 72.41 / 36.24 | 12.01 / 31.95 / 17.46 | 4539 | 4029 |
| D1 | Evidence-level SAVE-SCL | 19.85 / 76.24 / 31.49 | 10.65 / 31.75 / 15.95 | 5820 | 4515 |
| D2 | Heuristic relation hard negatives | 19.43 / 76.50 / 30.99 | 10.75 / 32.08 / 16.11 | 5964 | 4520 |
| E3 | True FP label preference | 28.44 / 69.84 / 40.42 | 15.55 / 30.63 / 20.63 | 3720 | 2983 |
| E4 | MIMO v3 Gold + Evidence | 22.04 / 84.69 / 34.98 | 10.08 / 35.38 / 15.69 | 5821 | 5317 |

Key findings:

- Evidence supervision consistently helps compared with gold-only training.
- Evidence-level contrastive learning alone does not necessarily reduce false positives.
- True false-positive label preference is currently the most effective way to improve RE precision.
- MIMO v3 increases coverage and recall, but it over-predicts positive relations.
- E5 validates that mined false-positive preference filtering improves precision and F1 on `dataset/val.json`.

### Closed-Source Model Reference

| Model | NER Precision | NER Recall | NER F1 | RE Precision | RE Recall | RE F1 |
|---|---:|---:|---:|---:|---:|---:|
| Gpt-5.5 | 57.37 | 76.18 | 65.45 | 22.02 | 42.57 | 29.00 |

### Set-RE Validation Results

Set-RE predicts the relation set for a whole text instead of classifying every entity pair. These are validation-set results.

| Model | Training Data | Entity F1 | Oracle RE F1 | End-to-End RE F1 |
|---|---|---:|---:|---:|
| Qwen2.5-3B | Gold Only | 58.05 | 16.79 | 4.92 |
| Qwen2.5-3B | Gold + VEKG Evidence | 59.41 | 19.80 | 9.15 |
| Qwen3-4B | Gold Only | 66.07 | 32.92 | 10.25 |
| Qwen3-4B | Gold + VEKG Evidence | 67.91 | 38.18 | 17.88 |
| Qwen3-4B | Gold + VEKG Evidence + RE-set loss weight 3.0 | 67.77 | 37.96 | 17.84 |
| Qwen2.5-7B | Gold + VEKG Evidence | 65.18 | 36.87 | 14.16 |

Set-RE is cheaper than full-pair enumeration but has a stronger recall bottleneck, because the model must generate the complete relation set in one pass.

---

## How To Run

### Build MIMO v3 Pair-RE Training Data

```bash
python methods/pair_re/build_stage2_pair_re_data.py \
  --train_path dataset/train.json \
  --schema_path methods/pair_re/schema_sprd_stage1_simple_v6.json \
  --aux_evidence_path artifacts/processed_data/evidence_v2/mimo_v25_pro_aux_v3_full.jsonl \
  --output_path artifacts/processed_data/pair_re/train_stage2_pair_re_mimo_v3_all_evidence_conservative.jsonl
```

Current generated MIMO v3 Pair-RE data:

```text
artifacts/processed_data/pair_re/train_stage2_pair_re_mimo_v3_all_evidence_conservative.jsonl
```

Data summary:

| Item | Count |
|---|---:|
| raw train samples | 1000 |
| aux evidence records | 3334 |
| output training records | 9145 |
| `ner_predict` | 1000 |
| `ner_evidence` | 943 |
| `re_pair_predict_oracle_positive` | 2345 |
| `re_pair_predict_oracle_negative` | 2581 |
| `re_pair_evidence_oracle` | 2276 |

### Train E4

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --nproc_per_node=8 methods/pair_re/train_stage2_pair_re.py \
  --config methods/pair_re/configs/pair_re_mimo_v3_gold_plus_evidence_qwen3_4b.yaml
```

E4 checkpoint:

```text
artifacts/checkpoints/pair_re/stage2_pair_re_mimo_v3_gold_plus_evidence_qwen3_4b/final
```

Merged E4 model:

```text
artifacts/merged_models/pair_re/stage2_pair_re_mimo_v3_gold_plus_evidence_qwen3_4b_merged
```

### Evaluate E4 On Validation Set

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python methods/pair_re/evaluate_stage2_pair_re_vllm.py \
  --model_path artifacts/merged_models/pair_re/stage2_pair_re_mimo_v3_gold_plus_evidence_qwen3_4b_merged \
  --tokenizer_path artifacts/merged_models/pair_re/stage2_pair_re_mimo_v3_gold_plus_evidence_qwen3_4b_merged \
  --test_path dataset/val.json \
  --schema_path methods/pair_re/schema_sprd_stage1_simple_v6.json \
  --output_dir artifacts/evals/pair_re/val_stage2_pair_re_mimo_v3_gold_plus_evidence_qwen3_4b_vllm \
  --dtype half \
  --batch_size 128 \
  --max_input_length 2048 \
  --max_model_len 4096 \
  --use_chat_template true \
  --trust_remote_code true \
  --gpu_memory_utilization 0.9 \
  --tensor_parallel_size 4
```

### Mine E4 False Positives For E5

This step uses `dataset/train.json`, because it constructs second-stage training data. It is not validation or test evaluation.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python methods/pair_re/evaluate_stage2_pair_re_vllm.py \
  --model_path artifacts/merged_models/pair_re/stage2_pair_re_mimo_v3_gold_plus_evidence_qwen3_4b_merged \
  --tokenizer_path artifacts/merged_models/pair_re/stage2_pair_re_mimo_v3_gold_plus_evidence_qwen3_4b_merged \
  --test_path dataset/train.json \
  --schema_path methods/pair_re/schema_sprd_stage1_simple_v6.json \
  --output_dir artifacts/evals/pair_re/mine_train_mimo_v3_gold_plus_evidence_oracle_vllm \
  --dtype half \
  --batch_size 128 \
  --max_input_length 2048 \
  --max_model_len 4096 \
  --use_chat_template true \
  --trust_remote_code true \
  --gpu_memory_utilization 0.9 \
  --tensor_parallel_size 4 \
  --skip_end_to_end true
```

Then build preference data:

```bash
python methods/save_scl/build_save_spl_from_pair_predictions.py \
  --prediction_path artifacts/evals/pair_re/mine_train_mimo_v3_gold_plus_evidence_oracle_vllm/test_predictions.json \
  --schema_path methods/pair_re/schema_sprd_stage1_simple_v6.json \
  --output_path artifacts/save_scl_data/train_save_spl_mimo_v3_mined_preferences.jsonl \
  --max_false_positive 3600 \
  --max_positive_confusion 800 \
  --max_per_rejected_label 900
```

Mined preference data summary:

| Item | Count |
|---|---:|
| candidate errors | 6141 |
| output preference pairs | 3627 |
| false-positive preferences | 3600 |
| positive-confusion preferences | 27 |

### Train E5: FP Preference

The code lives under `methods/save_scl/` for historical reasons. In this experiment the actual objective is **SAVE-SPL / false-positive label preference**, not the older evidence-level SAVE-SCL.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --master_port=29544 --nproc_per_node=8 \
  methods/save_scl/train_stage2_pair_re_save_scl.py \
  --config methods/save_scl/configs/save_spl_mimo_v3_qwen3_4b.yaml \
  --gradient_accumulation_steps 8
```

E5 checkpoint:

```text
artifacts/checkpoints/pair_re/stage2_pair_re_mimo_v3_save_spl_pref_qwen3_4b/final
```

Merged E5 model:

```text
artifacts/merged_models/pair_re/stage2_pair_re_mimo_v3_fp_pref_qwen3_4b_merged
```

### Evaluate E5 On Validation Set

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python methods/pair_re/evaluate_stage2_pair_re_vllm.py \
  --model_path artifacts/merged_models/pair_re/stage2_pair_re_mimo_v3_fp_pref_qwen3_4b_merged \
  --tokenizer_path artifacts/merged_models/pair_re/stage2_pair_re_mimo_v3_fp_pref_qwen3_4b_merged \
  --test_path dataset/val.json \
  --schema_path methods/pair_re/schema_sprd_stage1_simple_v6.json \
  --output_dir artifacts/evals/pair_re/val_stage2_pair_re_mimo_v3_fp_pref_qwen3_4b_vllm \
  --dtype half \
  --batch_size 128 \
  --max_input_length 2048 \
  --max_model_len 4096 \
  --use_chat_template true \
  --trust_remote_code true \
  --gpu_memory_utilization 0.9 \
  --tensor_parallel_size 4
```

---

## Project Structure

```text
Distill/
├── dataset/
│   ├── train.json
│   ├── val.json
│   └── test.json
├── methods/
│   ├── pair_re/
│   │   ├── build_stage2_pair_re_data.py
│   │   ├── train_stage2_pair_re.py
│   │   ├── evaluate_stage2_pair_re_vllm.py
│   │   ├── stage2_pair_re_protocol.py
│   │   ├── data_loader_stage2_pair_re.py
│   │   ├── schema_sprd_stage1_simple_v6.json
│   │   └── configs/
│   ├── save_scl/
│   │   ├── build_save_spl_from_pair_predictions.py
│   │   ├── train_stage2_pair_re_save_scl.py
│   │   └── configs/
│   └── legacy_grounded_id_v1/
├── artifacts/
│   ├── processed_data/
│   ├── save_scl_data/
│   ├── checkpoints/
│   ├── merged_models/
│   └── evals/
├── ADELIE/
├── TKRE/
└── distilling-step-by-step/
```

External reference repositories are kept locally for method comparison:

| Repo | Local Path | Role |
|---|---|---|
| ADELIE | `ADELIE/` | Information extraction reference |
| TKRE | `TKRE/` | Knowledge-guided RE reference |
| Distilling Step-by-Step | `distilling-step-by-step/` | Rationale supervision reference |

---

## Repository Migration

Remote repository:

```text
https://github.com/October003/SPRD.git
```

This repository is intended to store code, configs, schemas, README notes, and the small original dataset files. It does not store generated experiment artifacts or model weights.

Ignored local outputs:

```text
artifacts/
*.safetensors
*.bin
*.pt
*.pth
*.ckpt
.env*
*.local
```

The local `artifacts/` directory contains processed data, checkpoints, merged models, logs, and evaluation outputs. These files should be regenerated or moved separately with `rsync` / `scp` if needed.

Push from the current server:

```bash
git remote add origin https://github.com/October003/SPRD.git
git push -u origin main
```

Clone on a new server:

```bash
git clone --recurse-submodules https://github.com/October003/SPRD.git
cd SPRD
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

Minimum new-server setup:

```bash
conda create -n distill python=3.10 -y
conda activate distill

pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.57.6 peft==0.19.1 datasets accelerate pyyaml
pip install vllm==0.7.3 scipy scikit-learn
```

Expected local base model path used by configs:

```text
/data/users/ysj/Code/models/Qwen3-4B-Instruct-2507
```

If the new server uses a different model path, update:

```text
methods/pair_re/configs/pair_re_mimo_v3_gold_plus_evidence_qwen3_4b.yaml
methods/save_scl/configs/save_spl_mimo_v3_qwen3_4b.yaml
```

Current experiment convention:

- Current model-selection comparisons use `dataset/val.json`.
- `dataset/test.json` is held out for final reporting and should not be mixed with validation results.
- E4 means MIMO v3 Gold + Evidence.
- E5 means E4 continued with mined false-positive label preference, implemented via the historical `methods/save_scl/` training code but using `contrastive_loss_type: preference`.

After restarting Codex on a new server, first inspect:

```bash
git status --short
sed -n '1,260p' README.md
```

Then continue from the validation workflow in [How To Run](#how-to-run).

---

## Related Work

- Distilling Step-by-Step: rationale as intermediate supervision.
- RevThink: reverse reasoning and candidate verification.
- QCRD: quality-guided contrastive rationale distillation.
- TKRE: knowledge-guided relation extraction.
- ADELIE: LLM-based information extraction reference.

---

## Citation

```bibtex
@article{mcbie,
  title={MCBIE: A Low-Resource Dataset and Verified Evidence-Guided Hard Contrastive Framework for Minor Crop Breeding Information Extraction},
  author={},
  year={2026}
}
```
