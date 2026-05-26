# SPRD: Schema-aware Purified Rationale Distillation for Low-resource Agricultural Information Extraction

SPRD 是一个面向低资源农业/育种信息抽取的 **Schema-aware Purified Rationale Distillation** 框架。它不再把通用 CoT 当作蒸馏目标，而是把 rationale 改造成 **IE-specific structured evidence**，并通过 verification、multi-teacher purification、schema-aware hard negatives 和 candidate-level contrastive learning 来提升 NER/RE 的监督质量。

本仓库当前推荐路径是：

```text
Qwen2.5-7B-Instruct + LoRA + CausalLM + SPRD Module A/B/C/D + 单机/多机多卡训练
```

T5/Seq2Seq 相关逻辑只作为 legacy baseline 兼容路径，不是完整 SPRD 主实现。

---

## 1. 核心任务

目标是从农业/杂粮育种文本中抽取结构化信息。

### 1.1 NER

识别 12 种实体类型：

| 标签 | 含义 | 示例 |
|---|---|---|
| `CROP` | 作物 | 谷子、玉米 |
| `VAR` | 品种 | 晋谷21号 |
| `TRT` | 性状 | 株高、千粒重、抗倒伏性 |
| `GST` | 生育时期 | 出苗期、拔节期 |
| `GENE` | 基因 | Waxy、Rht-B1 |
| `QTL` | 数量性状位点 | qPH3.1 |
| `MRK` | 分子标记 | SSR-Xgwm20 |
| `CHR` | 染色体 | Chr1、Chr2 |
| `BM` | 育种方法 | 杂交育种、回交 |
| `CROSS` | 亲本/杂交组合 | A×B |
| `ABS` | 非生物胁迫 | 干旱胁迫、盐胁迫 |
| `BIS` | 生物胁迫 | 螟虫、蚜虫 |

### 1.2 RE

抽取 6 种关系类型：

| 标签 | 含义 | 示例 |
|---|---|---|
| `CON` | contains / belongs-to / category relation | `CROP-CON-VAR` |
| `USE` | uses / adopts / utilizes | `BM-USE-QTL`, `VAR-USE-BM` |
| `HAS` | has / carries / exhibits | `VAR-HAS-TRT` |
| `AFF` | affects / regulates / associated with | `GENE-AFF-TRT`, `ABS-AFF-TRT` |
| `OCI` | occurs in / observed during | `TRT-OCI-GST` |
| `LOI` | located in / mapped to / linked to | `QTL-LOI-TRT`, `QTL-LOI-CHR` |

注意：关系标签只有 6 种，但 `head_type-relation-tail_type` 的具体组合很多。当前实现采用 **frequency-aware schema**：

```text
实体类型 / 关系类型 = 硬约束
关系组合 = 频率先验，不作为绝对硬白名单
gold annotation = 永远优先，不被 schema 删除
rare observed pattern = 保留，但低分
unseen pattern = 不作为 teacher positive，可转 hard negative
```

---

## 2. 当前项目结构

推荐目录结构如下：

```text
SPRD/
├── configs/
│   ├── qwen1.5b_sprd.yaml
│   ├── llama3b_p100_sprd.yaml
│   ├── qwen7b_sprd_lora_a100x4.yaml
│   ├── qwen7b_sprd_fullft_a100x4.yaml
│   ├── qwen7b_sprd_multigpu_patch.yaml
│   ├── ds_zero2_sprd.json
│   ├── ds_zero3_sprd.json
│   ├── schema.yaml
│   └── teachers.yaml
├── dataset/
│   ├── train.json
│   ├── val.json
│   └── test.json
├── prompts/
│   ├── __init__.py
│   └── schema_evidence.py
├── scripts/
│   ├── 00_setup_env.sh
│   ├── 01_augment_sprd.sh
│   ├── 02_train_sprd_multigpu.sh
│   ├── 03_evaluate_sprd.sh
│   ├── 04_evaluate_sprd_oracle_re.sh
│   ├── 05_run_full_sprd.sh
│   └── README_sprd_commands.md
└── src/
    ├── __init__.py
    ├── augment_sprd.py
    ├── config.py
    ├── data_loader.py
    ├── evaluate.py
    ├── metrics.py
    ├── model_utils.py
    ├── purification.py
    ├── schema.py
    ├── teacher_clients.py
    ├── train.py
    └── utils.py
```

### 2.1 关键文件职责

| 文件 | 作用 |
|---|---|
| `src/augment_sprd.py` | SPRD 数据增强入口，串联 Module A/B/C/D |
| `src/schema.py` | frequency-aware schema，提供 `get_schema_status()` / `is_schema_valid()` 等 |
| `src/purification.py` | Module C，多教师 evidence/candidate 净化 |
| `src/model_utils.py` | `SPRDTrainer`、多任务 loss、candidate-level contrastive |
| `src/train.py` | 训练入口，支持 Qwen CausalLM、LoRA、DeepSpeed、多卡 |
| `src/evaluate.py` | rationale-free 推理评估，支持 LoRA adapter 自动加载 |
| `src/metrics.py` | NER/RE micro-F1、per-type F1、sample_id 隔离 |
| `src/data_loader.py` | json/jsonl 加载、NER/RE 展开、linearize/parse |
| `src/config.py` | YAML + CLI 配置解析 |
| `src/teacher_clients.py` | 多教师 API 池，支持 `multi_teacher` 和 `multi_sample` |
| `prompts/schema_evidence.py` | Module A/B/C/D prompt 和 schema formatter |
| `configs/schema.yaml` | 实体/关系 schema、触发词、frequency-aware policy |
| `configs/teachers.yaml` | 多教师池配置 |
| `configs/ds_zero2_sprd.json` | 推荐默认 DeepSpeed ZeRO-2 配置 |
| `configs/ds_zero3_sprd.json` | 显存不足时使用 ZeRO-3 |

---

## 3. 方法概览

SPRD 分为三个阶段：

```text
Stage 1: 数据增强
  raw gold data
    -> Module A: Schema-aware Evidence
    -> Module B: Discriminative Verification
    -> Module C: Multi-teacher Purification
    -> Module D: Hard Negatives + Candidate Contrastive Pairs

Stage 2: 多任务训练
  predict_ner / predict_re
  explain_ner / explain_re
  forward_ner / forward_re
  verify_ner / verify_re
  candidate-level contrastive

Stage 3: rationale-free inference
  predict_ner: text -> entities
  predict_re: text + predicted_entities -> relations
```

---

## 4. Module A: Schema-aware Evidence Distillation

Module A 将普通 rationale 改造成 IE-specific evidence。

### 4.1 NER evidence 格式

```text
[ENTITY] 晋谷21号
[TYPE] VAR
[EVIDENCE_SPAN] 晋谷21号
[CONTEXT_TRIGGER] 品种 / 选育 / 审定
[BOUNDARY_REASON] 完整品种名，包含编号后缀
[SCHEMA_NOTE] VAR 表示审定/登记/推广的品种名称
```

### 4.2 RE evidence 格式

```text
[HEAD] 晋谷21号 ([TYPE] VAR)
[RELATION] USE
[TAIL] 杂交育种 ([TYPE] BM)
[EVIDENCE_SENTENCE] 晋谷21号采用杂交育种方法选育而成
[TRIGGER] 采用
[SCHEMA] VAR-USE-BM，品种采用育种方法
[HEAD_ROLE] 品种
[TAIL_ROLE] 育种方法
```

### 4.3 关键实现

| 组件 | 说明 |
|---|---|
| `SCHEMA_EVIDENCE_PROMPTS` | evidence 生成 prompt |
| `format_entity_types(schema)` | 动态注入实体 schema |
| `format_relation_schema(schema)` | 动态注入 top-K 关系组合、触发词和 schema policy |
| `parse_evidence_entities()` | block-splitting 解析 `[ENTITY]` blocks |
| `parse_evidence_relations()` | block-splitting 解析 `[HEAD]` blocks |

---

## 5. Module B: Discriminative Verification

Module B 不生成新标签，而是判别 candidate 是否被文本支持。

### 5.1 NER verification 格式

```text
[ENTITY] 晋谷21号
[TYPE] VAR
[SUPPORTED] Yes
[EVIDENCE] 晋谷21号
[ERROR_TYPE] none
```

错误类型：

```text
none / wrong_boundary / wrong_type / hallucinated / ambiguous
```

### 5.2 RE verification 格式

```text
[HEAD] 晋谷21号 ([TYPE] VAR)
[RELATION] USE
[TAIL] 杂交育种 ([TYPE] BM)
[SUPPORTED] Yes
[EVIDENCE] 晋谷21号采用杂交育种方法选育而成
[SCHEMA_VALID] Yes
[SCHEMA_STATUS] core
[ERROR_TYPE] none
```

错误类型：

```text
none / wrong_relation / wrong_type / schema_violation / hallucinated / unsupported
```

### 5.3 训练权重

```text
verify_ner 使用 ner_gamma = 0.05
verify_re  使用 re_gamma  = 0.10
```

hard negative 只进入 verification/candidate contrastive，不进入 `predict_*` 主任务 CE loss。

---

## 6. Module C: Schema-aware Multi-teacher Purification

Module C 将多个 teacher 的 evidence/candidates 净化为 consolidated supervision。

### 6.1 净化层

| 层 | 类型 | 规则 |
|---|---|---|
| Layer 1 | 硬约束 | entity/head/tail 必须可在原文定位 |
| Layer 2 | schema status | 关系组合用 `core/observed/rare/unseen/...` 打分，而非简单硬过滤 |
| Layer 3 | 软评分 | 多教师 agreement 越高，分数越高 |
| Layer 4 | 硬约束 | gold 永远保留，不被 schema 或 teacher 覆盖 |

### 6.2 schema status

`schema.py` 中推荐提供：

```python
get_schema_status(head_type, relation, tail_type, schema)
```

返回：

```text
core / observed / rare / prior / label_only / unseen / invalid_entity / invalid_relation
```

处理策略：

| status | 策略 |
|---|---|
| `core` | 强正向 prior |
| `observed` | 正常保留 |
| `rare` | 长尾真实组合，保留但分数较低 |
| `prior` | 来自 YAML domain prior，保守保留 |
| `label_only` | label 合法但组合不确定，低分 |
| `unseen` | 非 gold candidate 不作为 positive，可转 hard negative |
| `invalid_entity` / `invalid_relation` | 标签非法，转 hard negative 或丢弃 |

---

## 7. Module D: Hard Negative + Candidate-level Contrastive

Module D 重点提升 RE 的判别能力。

### 7.1 hard negative 类型

| 类型 | 来源 | 用途 |
|---|---|---|
| `schema_unseen` | 未在 train 中出现的组合 | 学习 schema 边界 |
| `schema_invalid_label` | 非法实体/关系标签 | 学习标签空间边界 |
| `schema_valid_unsupported` | schema 合法但文本不支持 | 学习 evidence grounding |
| `discovery_false_positive` | teacher discovery 抽到但 verification 判 No | 抑制 LLM false positive |
| `teacher_conflict` | 多教师对同一 span/pair 判断冲突 | 学习易混候选 |

### 7.2 Candidate-level contrastive

每个 pair 使用不同 candidate input：

```text
Positive:
candidate_verify: <text> [CANDIDATE] [H] ... [R] correct_rel ...
Target:
[SUPPORTED] Yes ...

Negative:
candidate_verify: <text> [CANDIDATE] [H] ... [R] wrong_rel ...
Target:
[SUPPORTED] No ...
```

ranking loss：

```text
score = - CE_loss
L = max(0, margin - score_pos + score_neg)
```

等价实现：

```text
L = max(0, margin + loss_pos - loss_neg)
```

---

## 8. 数据流

### 8.1 原始数据

`dataset/train.json`、`val.json`、`test.json` 是 JSON list 或 JSONL 均可。每条样本推荐格式：

```json
{
  "id": "sample_001",
  "text": "晋谷21号采用杂交育种方法选育而成，具有抗倒伏性。",
  "entities": [
    {"text": "晋谷21号", "label": "VAR"},
    {"text": "杂交育种", "label": "BM"},
    {"text": "抗倒伏性", "label": "TRT"}
  ],
  "relations": [
    {
      "head": "晋谷21号",
      "head_type": "VAR",
      "label": "USE",
      "tail": "杂交育种",
      "tail_type": "BM"
    },
    {
      "head": "晋谷21号",
      "head_type": "VAR",
      "label": "HAS",
      "tail": "抗倒伏性",
      "tail_type": "TRT"
    }
  ]
}
```

### 8.2 任务展开

`expand_ie_tasks()` 会把一条 raw sample 展开成：

```text
task_type=ner -> target: entities only
task_type=re  -> target: relations only if pipeline_re=true
```

这点非常重要：NER 样本不能把 relations 混进 target。

### 8.3 增强数据

`augment_sprd.py` 输出推荐字段：

```json
{
  "text": "...",
  "task_type": "re",
  "is_consistent": true,
  "is_hard_negative": false,
  "purified_evidence": "...",
  "purified_entities": [],
  "purified_relations": [],
  "verify_examples": [],
  "contrastive_candidates": [],
  "purification_report": {}
}
```

hard negative 样本：

```json
{
  "text": "...",
  "task_type": "re",
  "is_hard_negative": true,
  "verify_input": "...",
  "verify_target": "[SUPPORTED] No ...",
  "negative_type": "schema_valid_unsupported"
}
```

---

## 9. Loss 设计

### 9.1 NER

NER 以主任务预测为主：

```text
L_NER = 0.85 * L_pred + 0.10 * L_evidence + 0.05 * L_verify
```

### 9.2 RE

RE 更依赖 evidence、verification 和 contrastive：

```text
L_RE = 0.60 * L_pred
     + 0.20 * L_evidence
     + 0.10 * L_verify
     + 0.15 * L_contrastive
```

### 9.3 hard negative 隔离

```text
is_hard_negative=True
  -> 不进入 predict/explain/forward
  -> 只进入 verify / candidate contrastive
```

### 9.4 Candidate-level contrastive

```text
L_cand = mean(max(0, margin + loss_pos - loss_neg))
```

---

## 10. 环境安装

### 10.1 Conda 环境

```bash
conda create -n sprd python=3.10 -y
conda activate sprd
```

### 10.2 PyTorch

根据 CUDA 版本安装。CUDA 12.4 示例：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 10.3 Python 依赖

```bash
pip install transformers datasets peft accelerate sentencepiece protobuf openai pyyaml tqdm numpy pandas scikit-learn
```

如果使用 DeepSpeed：

```bash
pip install deepspeed
```

如果使用 FlashAttention：

```bash
pip install flash-attn --no-build-isolation
```

只有在环境确实支持时，才在 config 中启用：

```yaml
attn_implementation: flash_attention_2
```

---

## 11. 配置文件

### 11.1 `configs/schema.yaml`

schema 采用 frequency-aware policy：

```yaml
schema_policy:
  use_frequency_schema: true
  allowed_patterns_are_hard: false
  keep_rare_patterns: true
  gold_override_schema: true
  core_coverage: 0.95
  min_core_count: 5
  prompt_top_k: 10
```

实体类型和关系类型仍在 YAML 中定义。`allowed_patterns` 是 domain prior，不是 exhaustive hard whitelist。

正式实验时，relation pattern 频率应只从 `train.json` 推导，避免使用 val/test 分布造成泄漏。

### 11.2 `configs/teachers.yaml`

不要把 API key 写进 YAML。使用环境变量：

```bash
export DEEPSEEK_API_KEY="..."
export QWEN_API_KEY="..."
export OPENAI_API_KEY="..."  # optional
```

推荐 teacher 配置包含：

```yaml
teachers:
  - name: deepseek_v3_low_temp
    provider: deepseek
    model: deepseek-v3.2
    api_key_env: DEEPSEEK_API_KEY
    base_url: https://api3.wlai.vip/v1
    temperature: 0.2
    enabled: true

  - name: qwen_plus_mid_temp
    provider: qwen
    model: qwen-plus
    api_key_env: QWEN_API_KEY
    base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
    temperature: 0.5
    enabled: true
```

`multi_teacher` 模式要求至少 2 个可用 teacher。

`multi_sample` 模式可以使用同一个 provider 的多温度采样：

```yaml
sample_temperatures: [0.2, 0.6, 1.0]
```

### 11.3 推荐训练配置

当前仓库里可直接使用的训练配置包括：

- `configs/qwen1.5b_sprd.yaml`：1.5B LoRA，适合本机快速验证流程
- `configs/llama3b_p100_sprd.yaml`：3B LoRA，适合 P100 环境
- `configs/qwen7b_sprd_lora_a100x4.yaml`：7B LoRA，适合 A100 x4
- `configs/qwen7b_sprd_fullft_a100x4.yaml`：7B 全参训练，适合 A100 x4

推荐核心字段：

```yaml
model_type: causal
dataset_dir: dataset
augmented_path: dataset/train_sprd_augmented.json
sprd_enabled: true
pipeline_re: true

use_lora: true
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_modules: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj

use_deepspeed: true
deepspeed_config: configs/ds_zero2_sprd.json

gradient_checkpointing: true
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 8

ner_alpha: 0.85
ner_beta: 0.10
ner_gamma: 0.05
re_alpha: 0.60
re_beta: 0.20
re_gamma: 0.10

contrastive_enabled: true
contrastive_lambda: 0.15
contrastive_margin: 0.5
contrastive_temperature: 1.5
contrastive_sample_interval: 500

schema_config_path: configs/schema.yaml
```

### 11.4 DeepSpeed 配置

默认推荐：

```yaml
deepspeed_config: configs/ds_zero2_sprd.json
```

如果显存不足，再切换：

```yaml
deepspeed_config: configs/ds_zero3_sprd.json
```

ZeRO-2 一般更快；ZeRO-3 更省显存但更慢。

---

## 12. 启动命令

以下命令按当前仓库脚本整理，保留能直接跑通的主流程。

### 12.1 环境准备

```bash
conda create -n sprd python=3.10 -y
conda activate sprd
pip install -r requirements.txt
```

如果 `requirements.txt` 不完整，再补：

```bash
pip install deepspeed
```

### 12.2 初始化环境变量

```bash
source scripts/00_setup_env.sh
```

### 12.3 生成增强数据

多教师模式：

```bash
export DEEPSEEK_API_KEY="..."
export QWEN_API_KEY="..."

MODE=multi_teacher \
DATASET_PATH=dataset/train.json \
OUTPUT_PATH=dataset/train_sprd_augmented.json \
SCHEMA_CONFIG=configs/schema.yaml \
TEACHERS_CONFIG=configs/teachers.yaml \
bash scripts/01_augment_sprd.sh
```

如果只有一个 teacher，可用单教师模式做调试：

```bash
export DEEPSEEK_API_KEY="..."

MODE=single_teacher \
MODEL=deepseek-v3.2 \
BASE_URL=https://api3.wlai.vip/v1 \
DATASET_PATH=dataset/train.json \
OUTPUT_PATH=dataset/train_sprd_augmented.json \
SCHEMA_CONFIG=configs/schema.yaml \
bash scripts/01_augment_sprd.sh
```

### 12.4 训练

本机快速验证推荐 1.5B：

```bash
NUM_GPUS=1 \
USE_TORCHRUN=false \
CONFIG_PATH=configs/qwen1.5b_sprd.yaml \
bash scripts/02_train_sprd_multigpu.sh
```

P100 环境可用 3B：

```bash
NUM_GPUS=1 \
USE_TORCHRUN=false \
CONFIG_PATH=configs/llama3b_p100_sprd.yaml \
bash scripts/02_train_sprd_multigpu.sh
```

A100 x4 训练 7B LoRA：

```bash
NUM_GPUS=4 \
CONFIG_PATH=configs/qwen7b_sprd_lora_a100x4.yaml \
bash scripts/02_train_sprd_multigpu.sh
```

如果要覆盖增强数据或输出目录：

```bash
NUM_GPUS=4 \
CONFIG_PATH=configs/qwen7b_sprd_lora_a100x4.yaml \
AUGMENTED_PATH=dataset/train_sprd_augmented.json \
OUTPUT_DIR=outputs/qwen7b_sprd_run1 \
bash scripts/02_train_sprd_multigpu.sh
```

### 12.5 评估

正式评估：

```bash
MODEL_PATH=outputs/qwen1.5b_sprd_train_v1/final \
DATASET_PATH=dataset/test.json \
bash scripts/03_evaluate_sprd.sh
```

如果训练时改了 `output_dir`，这里同步改成对应的 `final` 目录。

Oracle RE 调试：

```bash
MODEL_PATH=outputs/qwen1.5b_sprd_train_v1/final \
bash scripts/04_evaluate_sprd_oracle_re.sh
```

### 12.6 一键完整流程

```bash
RUN_AUGMENT=true \
RUN_TRAIN=true \
RUN_EVAL=true \
NUM_GPUS=1 \
CONFIG_PATH=configs/qwen1.5b_sprd.yaml \
OUTPUT_DIR=outputs/qwen1.5b_sprd_train_v1 \
bash scripts/05_run_full_sprd.sh
```

如果增强数据已经存在：

```bash
RUN_AUGMENT=false \
NUM_GPUS=1 \
CONFIG_PATH=configs/qwen1.5b_sprd.yaml \
OUTPUT_DIR=outputs/qwen1.5b_sprd_train_v1 \
bash scripts/05_run_full_sprd.sh
```

---

## 13. `scripts/00_setup_env.sh`

公共环境脚本，被其他脚本 `source`。

### 13.1 作用

设置：

```bash
PROJECT_ROOT
PYTHONPATH
TOKENIZERS_PARALLELISM=false
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NCCL_ASYNC_ERROR_HANDLING=1
NCCL_DEBUG=WARN
NCCL_IB_DISABLE=1
```

### 13.2 何时修改

如果你在 InfiniBand 多机集群上训练，可能需要：

```bash
export NCCL_IB_DISABLE=0
```

如果是普通单机多卡工作站，保持默认 `NCCL_IB_DISABLE=1` 更稳。

### 13.3 手动使用

```bash
source scripts/00_setup_env.sh
```

---

## 14. 训练与评估脚本说明

### 14.1 `scripts/01_augment_sprd.sh`

数据增强脚本，内部调用：

```bash
python src/augment_sprd.py
```

支持三种模式：`multi_teacher`、`multi_sample`、`single_teacher`。

### 14.2 `scripts/02_train_sprd_multigpu.sh`

训练脚本，内部根据 `NUM_GPUS` 和 `USE_TORCHRUN` 自动选择：

```bash
python src/train.py --config <config>
```

或：

```bash
torchrun ... src/train.py --config <config>
```

### 14.3 `scripts/03_evaluate_sprd.sh`

正式评估脚本，内部调用：

```bash
python src/evaluate.py
```

默认是 Pipeline RE：先预测 NER，再基于预测实体预测 RE。

### 14.4 `scripts/04_evaluate_sprd_oracle_re.sh`

Oracle RE 调试脚本，使用 gold entities 作为 RE 输入，用来分析 NER 误差传播。

### 14.5 `scripts/05_run_full_sprd.sh`

一键流程脚本，按需串联：

```text
augment -> train -> evaluate
```

---

## 15. 推荐完整运行顺序

### 15.1 设置 API key

```bash
export DEEPSEEK_API_KEY="..."
export QWEN_API_KEY="..."
```

### 15.2 生成增强数据

```bash
MODE=multi_teacher \
DATASET_PATH=dataset/train.json \
OUTPUT_PATH=dataset/train_sprd_augmented.json \
SCHEMA_CONFIG=configs/schema.yaml \
TEACHERS_CONFIG=configs/teachers.yaml \
bash scripts/01_augment_sprd.sh
```

### 15.3 训练

```bash
NUM_GPUS=1 \
USE_TORCHRUN=false \
CONFIG_PATH=configs/qwen1.5b_sprd.yaml \
bash scripts/02_train_sprd_multigpu.sh
```

### 15.4 正式评估

```bash
MODEL_PATH=outputs/qwen1.5b_sprd_train_v1/final \
DATASET_PATH=dataset/test.json \
bash scripts/03_evaluate_sprd.sh
```

### 15.5 Oracle RE 分析

```bash
MODEL_PATH=outputs/qwen1.5b_sprd_train_v1/final \
bash scripts/04_evaluate_sprd_oracle_re.sh
```

---

## 16. Debug Checklist

### 20.1 import 报错

检查：

```bash
export PYTHONPATH=$(pwd)/src:$(pwd):$PYTHONPATH
```

或者运行：

```bash
source scripts/00_setup_env.sh
```

### 20.2 `from prompts import ...` 报错

确认 `prompts/__init__.py` 包含：

```python
from .schema_evidence import (
    SCHEMA_EVIDENCE_PROMPTS,
    VERIFICATION_PROMPTS,
    HARD_NEGATIVE_SCHEMA_PROMPTS,
    CANDIDATE_DISCOVERY_PROMPTS,
    format_relation_schema,
    format_entity_types,
)
```

### 20.3 `SPRD enabled but augmented_path not found`

先运行增强：

```bash
bash scripts/01_augment_sprd.sh
```

或在配置中设置正确路径：

```yaml
augmented_path: dataset/train_sprd_augmented.json
```

### 20.4 multi_teacher 只加载到 1 个 teacher

检查环境变量：

```bash
echo $DEEPSEEK_API_KEY
echo $QWEN_API_KEY
```

`multi_teacher` 模式至少需要 2 个可用 teacher。只有一个 provider 时，使用：

```bash
MODE=multi_sample bash scripts/01_augment_sprd.sh
```

### 20.5 CUDA OOM

依次尝试：

```yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
gradient_checkpointing: true
deepspeed_config: configs/ds_zero3_sprd.json
```

也可以降低：

```yaml
max_input_length: 1024
max_output_length: 384
```

### 20.6 多卡卡住

尝试：

```bash
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
```

如果是多机 InfiniBand 集群，可能需要：

```bash
export NCCL_IB_DISABLE=0
```

### 20.7 评估结果很低

检查 `test_predictions.json`：

```bash
python - <<'PY'
import json
p="outputs/qwen7b_sprd/test_predictions.json"
data=json.load(open(p, encoding="utf-8"))
for x in data["predictions"][:5]:
    print("TASK:", x["task_type"])
    print("INPUT:", x["input"][:200])
    print("PRED:", x["prediction"])
    print("GOLD:", x["gold"])
    print()
PY
```

重点看：

```text
- 是否输出了 evidence 而不是 [E]/[H] 格式
- CausalLM 是否裁掉了 prompt tokens
- pipeline_re 是否使用了 predicted entities
- tokenizer padding_side 是否为 left
```

---

## 21. 实验记录建议

每次实验建议记录：

```text
commit hash
schema.yaml 版本
teachers.yaml 版本
augment mode: single_teacher / multi_sample / multi_teacher
teacher models and temperatures
num augmented samples
num hard negatives
num verify examples
num contrastive pairs
qwen7b_sprd.yaml
DeepSpeed config
GPU 数量和型号
test_results.json
test_predictions.json
```

建议输出目录命名：

```text
outputs/
├── qwen7b_sprd_mt_ds2_seed42/
├── qwen7b_sprd_ms_ds2_seed42/
├── qwen7b_sprd_no_contrastive_seed42/
└── qwen7b_sprd_oracle_debug/
```

---

## 22. Ablation 建议

| 实验 | 设置 |
|---|---|
| Vanilla Qwen LoRA | `sprd_enabled=false`, `augmented_path=null` |
| + Module A | 只使用 `purified_evidence`，不加入 verify/contrastive |
| + Module A+B | 加入 `verify_examples` |
| + Module A+B+C | 使用 multi_teacher purification |
| + Module A+B+C+D | 加入 hard negatives + candidate contrastive |
| No candidate contrastive | `contrastive_enabled=false` 或 `contrastive_lambda=0` |
| Multi-sample vs Multi-teacher | `MODE=multi_sample` vs `MODE=multi_teacher` |
| ZeRO-2 vs ZeRO-3 | `ds_zero2_sprd.json` vs `ds_zero3_sprd.json` |

---

## 23. 论文/报告中推荐表述

SPRD 的核心贡献可以写成：

```text
We propose Schema-aware Purified Rationale Distillation (SPRD), which converts generic rationales into structured IE evidence, verifies candidate annotations discriminatively, purifies multi-teacher evidence with frequency-aware schema priors, and trains the student with task-specific prediction/evidence/verification losses plus candidate-level contrastive learning.
```

方法要点：

```text
1. IE-specific evidence instead of generic CoT.
2. Discriminative candidate verification.
3. Frequency-aware schema purification with gold override.
4. Hard-negative isolation from main CE supervision.
5. Candidate-level pairwise contrastive learning for RE.
6. Rationale-free inference.
```

---

## 24. 当前不再推荐的旧内容

以下旧内容已经不再作为 README 主线：

```text
- 旧版 DistillVeri 结果表
- T5-large 作为完整 SPRD 主模型
- Pipeline RE 使用 gold entities 作为正式评估
- allowed_patterns 作为 exhaustive hard whitelist
- hard negatives 混入 predict/explain 主任务
- 单教师静默退化为 multi_teacher
```

如需保留旧实验，请单独放到：

```text
docs/legacy_results.md
```

不要放在主 README 中，以免和当前 SPRD 实现混淆。

---

## 25. 引用

```bibtex
@article{sprd,
  title={SPRD: Schema-aware Purified Rationale Distillation for Low-resource Agricultural Information Extraction},
  author={},
  year={2026}
}
```

相关工作：

```text
Distilling Step-by-Step: label + rationale multi-task distillation
RevThink: backward/verification-style reasoning
Knowledge Purification: multi-teacher rationale purification
QCRD: quality-guided contrastive rationale distillation
```
