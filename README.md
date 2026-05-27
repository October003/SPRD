# SPRD: Schema-guided Stepwise, Reverse, and Contrastive Distillation for Low-resource Agricultural IE

SPRD 是一个面向低资源农业/育种信息抽取的蒸馏训练框架。当前版本的核心思想是：

```text
gold label 决定“抽取答案是什么”
teacher model 只生成“为什么 gold label 成立”的结构化 IE evidence
student / rule / optional discovery 负责暴露错误候选，用于 reverse verification 和 contrastive learning
```

因此，SPRD **不是让 teacher 在已有 gold label 的样本上重新标注一批 positive labels 再聚合**。  
相反，SPRD 采用 **gold-conditioned evidence distillation**：给定 `text + gold entities / gold relations`，让强 teacher 生成与 gold label 对齐的结构化中间监督信号。

当前推荐路径：

```text
Qwen2.5/Qwen3 Instruct student
+ LoRA / full fine-tuning
+ CausalLM text-to-text training
+ gold-conditioned IE evidence
+ reverse candidate verification
+ self-adversarial / rule-based contrastive negatives
+ rationale-free inference
```

T5/Seq2Seq 相关逻辑只作为 legacy baseline；Qwen CausalLM 是当前主线。

---

## 1. 方法定位

SPRD 融合了三类思想，但针对 IE 任务做了重构。

| 来源思想 | 原始动机 | SPRD 中的对应实现 |
|---|---|---|
| Distilling Step-by-Step | 用 LLM rationale 作为中间监督，训练时多任务学习，推理时不依赖 rationale | teacher 只基于 `text + gold label` 生成结构化 IE evidence |
| RevThink | 从答案反向检查问题，训练模型内化 reverse reasoning | `verify_ner / verify_re`: 从 candidate label 反查文本是否支持 |
| QCRD | positive/negative rationale contrastive distillation，用负知识提升学生 | gold evidence 作为 positive；student/rule/discovery 错误候选作为 negative |
| Knowledge Purification | 多教师 rationale 冲突时做净化 | 当前不作为主线；多采样/多教师仅用于 evidence quality filtering，不替代 gold |

一句话总结：

```text
SPRD = gold-conditioned structured evidence + reverse verification + contrastive negative learning
```

---

## 2. 核心原则

### 2.1 Gold controls labels

人工 gold 标注永远是主任务监督：

```text
predict_ner target = gold entities
predict_re  target = gold relations
```

teacher 不允许覆盖、删除或新增主任务 positive labels。

### 2.2 Teacher controls evidence

teacher 的职责是解释 gold label：

```text
text + gold entity   -> entity evidence
text + gold relation -> relation evidence
```

teacher 生成的内容用于：

```text
explain_ner / explain_re
forward_ner / forward_re
verification evidence
quality filtering
```

不用于替换 gold labels。

### 2.3 Negatives come from candidates, not pseudo-positive relabeling

负样本来源包括：

```text
rule-based hard negatives
student self-adversarial predictions
optional teacher discovery false positives
schema-valid but unsupported candidates
```

负样本不能进入 `predict_*` 或 `explain_*` 的普通 CE target，只能进入：

```text
verify_* target: SUPPORTED No
contrastive loss: repel negative rationale/candidate
```

### 2.4 Rationale-free inference

训练时可以使用 evidence、verification 和 contrastive losses；推理时只执行：

```text
predict_ner: text -> entities
predict_re: text + predicted entities -> relations
```

不需要 teacher，不需要 evidence，不需要 reverse verification。

---

## 3. 任务定义

目标是从农业/杂粮育种文本中抽取结构化信息。

### 3.1 NER

识别 12 种实体类型：

| 标签 | 含义 | 示例 |
|---|---|---|
| `CROP` | 作物种类 / crop species | foxtail millet, maize, rice |
| `VAR` | 品种、材料、品系、种质 | 晋谷21号, Yugu 1, recombinant inbred line |
| `TRT` | 性状、表型、指标、抗性/耐性 | plant height, grain yield, drought tolerance |
| `GST` | 生育时期 / developmental stage | seedling stage, flowering stage |
| `GENE` | 基因、等位基因、转录本、基因家族 | SiPSY1, Waxy, ABI5 |
| `QTL` | 数量性状位点 / trait locus | qPH3.1, qYPC7 |
| `MRK` | 分子标记 / SNP / SSR / InDel | RM190, SNP_12345 |
| `CHR` | 染色体 / linkage group | Chr1, chromosome 3, LG5 |
| `BM` | 育种或遗传分析方法 | GWAS, QTL mapping, marker-assisted selection |
| `CROSS` | 显式杂交组合 / 亲本组合 | A × B, cross combination |
| `ABS` | 非生物胁迫 | drought stress, NaCl, salt stress |
| `BIS` | 生物胁迫 | aphid infestation, rust disease |

### 3.2 RE

抽取 6 种关系类型：

| 标签 | 含义 | 常见模式 |
|---|---|---|
| `CON` | contains / belongs-to / alias / category | `CROP-CON-VAR`, `GENE-CON-GENE` |
| `USE` | uses / adopts / utilizes | `BM-USE-QTL`, `VAR-USE-BM` |
| `HAS` | has / carries / exhibits | `VAR-HAS-TRT`, `CROP-HAS-TRT` |
| `AFF` | affects / regulates / associated with | `GENE-AFF-TRT`, `ABS-AFF-TRT` |
| `OCI` | occurs in / observed during | `TRT-OCI-GST`, `GENE-OCI-GST` |
| `LOI` | located in / mapped to / linked to | `QTL-LOI-CHR`, `MRK-LOI-QTL` |

关系标签是硬集合；具体 `head_type-relation-tail_type` 组合是 frequency-aware schema prior，不是 exhaustive whitelist。

---

## 4. 数据格式

### 4.1 原始 gold 数据

`dataset/train.json`、`val.json`、`test.json` 支持 JSON list 或 JSONL。推荐格式：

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

### 4.2 任务展开

一条 raw sample 会展开成两个任务视图：

```text
task_type=ner -> target = gold entities only
task_type=re  -> target = gold relations only
```

NER 任务不能把 relations 混进 target；RE 任务可以使用 gold 或 predicted entities 作为上下文，但 relation target 仍然来自 gold。

---

## 5. Stage 1: Gold-conditioned Structured Evidence

### 5.1 NER evidence

输入 teacher：

```text
Text:
...

Gold entities:
[E] ABI5 [T] GENE
[E] foxtail millet [T] CROP
```

teacher 输出：

```text
[ENTITY] ABI5
[TYPE] GENE
[EVIDENCE_SPAN] ABI5
[CONTEXT_TRIGGER] ABA Insensitive 5 (ABI5); transcription factor
[BOUNDARY_REASON] ABI5 is an exact gene abbreviation span.
[SCHEMA_NOTE] GENE includes gene symbols and gene-family names.
```

训练任务：

```text
explain_ner input  = text + gold entity
explain_ner target = structured evidence for this gold entity
```

### 5.2 RE evidence

输入 teacher：

```text
Text:
...

Gold triples:
[H] ABA Insensitive 5 [T] GENE [R] CON [O] ABI5 [T] GENE
```

teacher 输出：

```text
[HEAD] ABA Insensitive 5 ([TYPE] GENE)
[RELATION] CON
[TAIL] ABI5 ([TYPE] GENE)
[EVIDENCE_SENTENCE] ABA Insensitive 5 (ABI5) is a basic leucine zipper transcription factor.
[TRIGGER] (ABI5)
[SCHEMA] GENE-CON-GENE; alias/full-name relation
[HEAD_ROLE] full name
[TAIL_ROLE] abbreviation
```

训练任务：

```text
explain_re input  = text + gold relation
explain_re target = structured evidence for this gold relation
```

### 5.3 Evidence filtering

teacher evidence 必须通过基本校验：

```text
entity evidence_span 可在 text 中定位
relation evidence_sentence 包含 head/tail 或能明确支持关系
输出 block 数量与 gold item 对齐
不能新增、删除、重命名 gold item
不能把 unsupported evidence 当作 positive rationale
```

如果 evidence 不合格：

```text
predict loss 仍然保留
evidence loss 降权或置 0
记录 conflict / bad_evidence
```

---

## 6. Stage 2: Reverse Candidate Verification

Verification 是 IE 版 RevThink：从候选答案反查文本证据。

### 6.1 verify_ner

输入：

```text
text: ABA Insensitive 5 (ABI5) is a basic leucine zipper transcription factor.
[CANDIDATE] [E] ABI5 [T] GENE
```

target：

```text
[SUPPORTED] Yes [EVIDENCE] ABI5 [ERROR_TYPE] none
```

错误候选：

```text
text: ABA Insensitive 5 (ABI5) is a basic leucine zipper transcription factor.
[CANDIDATE] [E] ABI5 [T] BIS
```

target：

```text
[SUPPORTED] No [EVIDENCE] not supported [ERROR_TYPE] wrong_type
```

### 6.2 verify_re

输入：

```text
text: ABA Insensitive 5 (ABI5) is a basic leucine zipper transcription factor.
[CANDIDATE] [H] ABA Insensitive 5 [T] GENE [R] CON [O] ABI5 [T] GENE
```

target：

```text
[SUPPORTED] Yes [EVIDENCE] ABA Insensitive 5 (ABI5) is a basic leucine zipper transcription factor. [ERROR_TYPE] none
```

错误候选：

```text
text: ABA Insensitive 5 (ABI5) is a basic leucine zipper transcription factor.
[CANDIDATE] [H] ABA Insensitive 5 [T] GENE [R] AFF [O] ABI5 [T] GENE
```

target：

```text
[SUPPORTED] No [EVIDENCE] not supported [ERROR_TYPE] wrong_relation
```

### 6.3 Verification error types

NER:

```text
none / wrong_boundary / wrong_type / hallucinated / ambiguous
```

RE:

```text
none / wrong_relation / wrong_type / schema_violation / hallucinated / unsupported
```

---

## 7. Stage 3: Negative Candidate Construction

负样本不是普通生成目标。负样本用于 verification 和 contrastive learning。

### 7.1 Rule-based negatives

冷启动阶段使用规则构造负样本。

NER negative types:

```text
wrong_type
wrong_boundary
partial_span
overlong_span
hallucinated
ambiguous_method_or_trait
```

RE negative types:

```text
wrong_relation
head_tail_swap
cross_entity
schema_valid_but_unsupported
schema_unseen
schema_invalid_label
```

### 7.2 Student self-adversarial negatives

这是最贴近 QCRD 的部分。流程：

```text
1. 先用 gold + teacher evidence 训练一个 warm-up student
2. 用 previous student checkpoint 在训练集上高温生成预测
3. student prediction - gold = self-adversarial negatives
4. 这些 negatives 进入 verify/contrastive，不进入 predict/explain CE
```

例子：

```text
student predicts:
[E] LD [T] BM

gold does not contain this span as BM
schema says LD is BM only when explicitly method/procedure
=> negative candidate
```

target：

```text
[SUPPORTED] No [EVIDENCE] not supported [ERROR_TYPE] ambiguous
```

### 7.3 Optional teacher discovery negatives

teacher 可做 text-only discovery，但只用于 false-positive mining：

```text
teacher discovers candidate
candidate not in gold
candidate passes locatability
candidate is not gold-overridden
=> optional hard negative
```

teacher discovery 不能生成新的 positive labels，也不能覆盖 gold。

---

## 8. Stage 4: Contrastive Distillation

Contrastive learning 学的是：

```text
pull student toward positive IE evidence
push student away from negative rationale/candidate explanations
```

### 8.1 Positive knowledge

来自 gold-conditioned teacher evidence：

```text
text + gold candidate -> high-quality structured evidence
```

### 8.2 Negative knowledge

来自：

```text
rule-based negative candidate
student self-adversarial negative candidate
optional teacher discovery false positive
```

负样本不能作为普通 explain target。错误 rationale 不能用 CE 直接训练模型生成。

### 8.3 Candidate-level contrastive loss

记：

```text
loss_pos = CE(student_output, positive_evidence_or_verify_yes)
loss_neg = CE(student_output, negative_rationale_or_verify_no)
score = - CE
```

ranking form:

```text
L_contrastive = mean(max(0, margin + loss_pos - loss_neg))
```

目标：

```text
positive candidate 的 loss 更小
negative candidate 的 loss 更大
```

在实现上，可先使用 conservative 版本：

```text
gold positives + hard negatives -> verify loss
```

再逐步加入 QCRD-style rationale contrastive。

---

## 9. Schema-aware Policy

`configs/schema.yaml` 使用 frequency-aware schema。

### 9.1 硬约束

```text
entity label set
relation label set
span locatability
```

### 9.2 软约束

```text
head_type-relation-tail_type prior
trigger words
train-derived empirical frequency
```

### 9.3 schema status

`schema.py` 推荐提供：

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
| `core` | 强 positive prior |
| `observed` | train 中观察到，正常保留 |
| `rare` | train 中低频观察到，保留但低权重 |
| `prior` | domain prior，需文本支持 |
| `label_only` | 候选级状态，不直接作为 positive |
| `unseen` | 非 gold 时可转 hard negative |
| `invalid_entity` | 标签非法，丢弃或 hard negative |
| `invalid_relation` | 关系标签非法，丢弃或 hard negative |

### 9.4 防止泄漏

正式实验中，empirical relation patterns 只能从 train split 推导：

```text
train -> schema frequency
val/test -> evaluation only
```

不要用 val/test 统计关系组合频率。

---

## 10. Multi-sample / Multi-teacher 的新定位

当前主线不依赖多教师。

### 10.1 推荐：multi_sample

同一个强 teacher，多温度采样：

```yaml
multi_sample:
  name_prefix: deepseek_v32_sample
  model: deepseek-ai/DeepSeek-V3.2
  temperatures: [0.2, 0.6, 1.0]
```

用途：

```text
生成多个 evidence variants
检查 evidence 是否稳定
过滤 hallucinated / ungrounded evidence
为 optional contrastive 生成多样 positive rationales
```

### 10.2 暂不推荐主打 multi_teacher

真正 multi_teacher 应该是不同模型或 provider：

```text
DeepSeek-V3.2
Qwen3-235B-A22B-Instruct
Kimi-K2-Instruct
```

但多教师可能引入 rationale conflict 和高资源成本。当前阶段建议：

```text
主实验：single_teacher or multi_sample
补充实验：true multi_teacher
```

论文表述上，不要把“同一模型不同温度”称为 multi-teacher，应称为：

```text
multi-sample teacher aggregation
```

---

## 11. 增强数据字段

推荐 clean trainable 格式：

```json
{
  "id": "sample_001_re",
  "text": "...",
  "task_type": "re",
  "gold_entities": [],
  "gold_relations": [],
  "target_entities": [],
  "target_relations": [],
  "evidence_target": "...",
  "verify_examples": [],
  "contrastive_candidates": [],
  "is_hard_negative": false,
  "sample_weight": 1.0,
  "evidence_weight": 1.0,
  "verify_weight": 1.0,
  "contrastive_weight": 1.0,
  "teacher_mode": "multi_sample",
  "quality_report": {}
}
```

Legacy 兼容格式可保留：

```json
{
  "text": "...",
  "task_type": "re",
  "purified_evidence": "...",
  "purified_entities": [],
  "purified_relations": [],
  "verify_examples": [],
  "contrastive_candidates": [],
  "purification_report": {}
}
```

---

## 12. Training Objectives

### 12.1 Total loss

```text
L = L_predict
  + λ_evd L_evidence
  + λ_ver L_verify
  + λ_ctr L_contrastive
```

### 12.2 Predict loss

Gold-only supervision:

```text
predict_ner: text -> gold entities
predict_re: text + entities -> gold relations
```

### 12.3 Evidence loss

Teacher-generated structured evidence for gold labels only:

```text
explain_ner: text + gold entity -> entity evidence
explain_re: text + gold relation -> relation evidence
```

### 12.4 Verification loss

Candidate-level Yes/No supervision:

```text
verify_ner: text + entity candidate -> SUPPORTED Yes/No
verify_re:  text + relation candidate -> SUPPORTED Yes/No
```

### 12.5 Contrastive loss

Positive evidence vs negative candidate/rationale:

```text
L_ctr = mean(max(0, margin + loss_pos - loss_neg))
```

### 12.6 Suggested weights

Conservative starting point:

```yaml
ner_alpha: 0.85
ner_beta: 0.10
ner_gamma: 0.05

re_alpha: 0.60
re_beta: 0.20
re_gamma: 0.10

contrastive_enabled: true
contrastive_lambda: 0.10
contrastive_margin: 0.5
```

If evidence quality is unstable:

```yaml
ner_beta: 0.05
re_beta: 0.10
```

If contrastive implementation is not mature:

```yaml
contrastive_enabled: false
```

---

## 13. Repository Structure

```text
SPRD/
├── configs/
│   ├── schema.yaml
│   ├── teachers.yaml
│   ├── qwen1.5b_sprd.yaml
│   ├── qwen7b_sprd_lora_a100x4.yaml
│   ├── ds_zero2_sprd.json
│   └── ds_zero3_sprd.json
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
│   └── 05_run_full_sprd.sh
└── src/
    ├── augment_sprd.py
    ├── teacher_clients.py
    ├── purification.py
    ├── schema.py
    ├── data_loader.py
    ├── model_utils.py
    ├── train.py
    ├── evaluate.py
    └── metrics.py
```

### 13.1 Key files

| 文件 | 职责 |
|---|---|
| `src/augment_sprd.py` | 生成 gold-conditioned evidence、verification、negatives、contrastive pairs |
| `src/teacher_clients.py` | OpenAI-compatible teacher API client，支持 single/multi_sample/multi_teacher |
| `src/purification.py` | evidence alignment、quality filtering、candidate cleaning |
| `src/schema.py` | frequency-aware schema status |
| `prompts/schema_evidence.py` | evidence / verification / discovery prompts |
| `src/model_utils.py` | SPRDTrainer、多任务 loss、contrastive loss |
| `src/train.py` | Qwen CausalLM + LoRA / DeepSpeed 训练 |
| `src/evaluate.py` | rationale-free NER/RE pipeline evaluation |
| `src/metrics.py` | NER/RE micro-F1、per-type F1 |

---

## 14. Environment

```bash
conda create -n sprd python=3.10 -y
conda activate sprd
```

Install PyTorch according to your CUDA version. Example for CUDA 12.4:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Install dependencies:

```bash
pip install transformers datasets peft accelerate sentencepiece protobuf openai pyyaml tqdm numpy pandas scikit-learn
pip install deepspeed
```

FlashAttention is optional:

```bash
pip install flash-attn --no-build-isolation
```

Only enable it when your environment supports it:

```yaml
attn_implementation: flash_attention_2
```

---

## 15. Teacher Configuration

### 15.1 Do not commit API keys

Prefer environment variables:

```bash
export DEEPSEEK_API_KEY="..."
```

Recommended `configs/teachers.yaml` for current `teacher_clients.py` after adding `api_key_env` support:

```yaml
api_key_env: DEEPSEEK_API_KEY
base_url: https://api.siliconflow.cn/v1

max_tokens: 4096
timeout: 120
max_retries: 5

system_prompt: >-
  You are an expert information extraction annotator in the agricultural and biological domain.
  Follow the requested schema and output format exactly. Do not add markdown fences,
  tables, or explanations outside the required tags. Use only evidence grounded in the text.

multi_sample:
  name_prefix: deepseek_v32_sample
  model: deepseek-ai/DeepSeek-V3.2
  temperatures: [0.2, 0.6, 1.0]

teachers:
  - name: deepseek_v32_low
    model: deepseek-ai/DeepSeek-V3.2
    temperature: 0.2
    enabled: true

  - name: deepseek_v32_mid
    model: deepseek-ai/DeepSeek-V3.2
    temperature: 0.6
    enabled: true

model: deepseek-ai/DeepSeek-V3.2
temperature: 0.3
```

If `teacher_clients.py` does not support `api_key_env`, either add support or use a local uncommitted config with `api_key`.

### 15.2 Recommended generation mode

Current recommended mode:

```bash
MODE=multi_sample
```

Use true `multi_teacher` only when you have genuinely different teacher models/providers.

---

## 16. Run Pipeline

### 16.1 Setup

```bash
source scripts/00_setup_env.sh
```

### 16.2 Generate augmented supervision

```bash
export DEEPSEEK_API_KEY="..."

MODE=multi_sample DATASET_PATH=dataset/train.json OUTPUT_PATH=dataset/train_sprd_augmented_clean.json SCHEMA_CONFIG=configs/schema.yaml TEACHERS_CONFIG=configs/teachers.yaml bash scripts/01_augment_sprd.sh
```

Single-teacher debug:

```bash
MODE=single_teacher DATASET_PATH=dataset/train.json OUTPUT_PATH=dataset/train_sprd_debug.json SCHEMA_CONFIG=configs/schema.yaml TEACHERS_CONFIG=configs/teachers.yaml bash scripts/01_augment_sprd.sh
```

### 16.3 Train

Fast local check:

```bash
NUM_GPUS=1 USE_TORCHRUN=false CONFIG_PATH=configs/qwen1.5b_sprd.yaml bash scripts/02_train_sprd_multigpu.sh
```

A100 x4 7B LoRA:

```bash
NUM_GPUS=4 CONFIG_PATH=configs/qwen7b_sprd_lora_a100x4.yaml AUGMENTED_PATH=dataset/train_sprd_augmented_clean.json OUTPUT_DIR=outputs/qwen7b_sprd_ms_seed42 bash scripts/02_train_sprd_multigpu.sh
```

### 16.4 Evaluate

Official pipeline evaluation:

```bash
MODEL_PATH=outputs/qwen7b_sprd_ms_seed42/final DATASET_PATH=dataset/test.json bash scripts/03_evaluate_sprd.sh
```

Oracle RE diagnostic:

```bash
MODEL_PATH=outputs/qwen7b_sprd_ms_seed42/final DATASET_PATH=dataset/test.json bash scripts/04_evaluate_sprd_oracle_re.sh
```

---

## 17. Evaluation Protocol

Formal evaluation must be rationale-free:

```text
1. predict_ner(text)
2. predict_re(text + predicted_entities)
3. compute NER/RE micro-F1 and per-type F1
```

Oracle RE is diagnostic only:

```text
predict_re(text + gold_entities)
```

Do not report Oracle RE as the main pipeline score.

---

## 18. Debug Checklist

### 18.1 `SPRD enabled but augmented_path not found`

Run augmentation first:

```bash
bash scripts/01_augment_sprd.sh
```

or set:

```yaml
augmented_path: dataset/train_sprd_augmented_clean.json
```

### 18.2 teacher config loads only one teacher

For `multi_sample`, check:

```yaml
multi_sample:
  model: deepseek-ai/DeepSeek-V3.2
  temperatures: [0.2, 0.6, 1.0]
```

For `multi_teacher`, at least two enabled teacher entries are required.

### 18.3 evidence quality is poor

Check:

```text
- evidence_span 是否能在 text 中 exact match
- relation evidence 是否包含 head/tail
- teacher 是否新增/删除/改写 gold item
- BM 是否过度抽取 LD/PCA/clustering/phylogeny
- label_only 是否被错误当作 positive
```

### 18.4 RE F1 很低

Check:

```text
- pipeline_re 是否使用 predicted entities
- RE input 是否包含足够 entity context
- relation parser 是否解析 [H]/[R]/[O]
- 负样本是否混入 predict_re CE
- schema_valid_but_unsupported 是否太多
```

### 18.5 CUDA OOM

Try:

```yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
gradient_checkpointing: true
deepspeed_config: configs/ds_zero3_sprd.json
```

Also reduce:

```yaml
max_input_length: 1024
max_output_length: 384
```

---

## 19. Ablation Plan

Recommended ablations:

| 实验 | 设置 |
|---|---|
| Vanilla LoRA | `sprd_enabled=false` |
| Gold + Evidence | `L_predict + L_evidence` |
| Gold + Evidence + Verify | add `verify_examples` |
| + Rule Negatives | add rule-based hard negatives |
| + Student Negatives | add self-adversarial negatives |
| + Contrastive | add candidate/rationale contrastive |
| No schema | remove schema-aware filtering |
| No reverse verification | remove `verify_*` |
| No student negatives | only rule negatives |
| multi_sample vs single | compare evidence stability |
| pipeline RE vs oracle RE | error propagation analysis |

Do not present same-model multi-temperature sampling as true multi-teacher.

---

## 20. Experiment Logging

Record every run:

```text
commit hash
schema.yaml version
schema_evidence.py version
teachers.yaml version
teacher mode: single_teacher / multi_sample / multi_teacher
teacher model and temperatures
number of raw samples
number of augmented task records
number of evidence targets
number of verify examples
number of hard negatives
number of contrastive pairs
student model
LoRA config
DeepSpeed config
GPU type/count
test_results.json
test_predictions.json
```

Suggested output names:

```text
outputs/
├── qwen7b_gold_only_seed42/
├── qwen7b_gold_evidence_seed42/
├── qwen7b_reverse_verify_seed42/
├── qwen7b_self_adv_ctr_seed42/
└── qwen7b_oracle_re_debug/
```

---

## 21. Paper Description

Recommended method description:

```text
We propose SPRD, a schema-guided stepwise, reverse, and contrastive distillation framework for low-resource agricultural information extraction. Instead of asking teacher models to relabel annotated data, SPRD conditions teacher generation on gold annotations and distills IE-specific structured evidence. It further trains the student with reverse candidate verification and contrastive negative learning, where hard negatives are constructed from schema-aware perturbations, student self-adversarial predictions, and optional teacher-discovery false positives. At inference time, SPRD performs rationale-free NER followed by pipeline RE.
```

Key contributions:

```text
1. Gold-conditioned IE-specific evidence instead of generic CoT or teacher relabeling.
2. Reverse candidate verification for NER/RE.
3. Schema-aware hard negative construction with gold override.
4. Student self-adversarial negative mining inspired by contrastive rationale distillation.
5. Candidate/rationale-level contrastive learning.
6. Rationale-free pipeline inference.
```

---

## 22. Legacy Content

The following are no longer the mainline design:

```text
- teacher-generated labels replacing gold labels
- multi-teacher label aggregation as the core method
- hard negatives mixed into predict/explain CE
- allowed_patterns as exhaustive hard whitelist
- pipeline RE using gold entities as formal evaluation
- generic CoT as rationale target
```

If needed, keep old experiments in:

```text
docs/legacy_results.md
```

---

## 23. Citation Placeholder

```bibtex
@article{sprd,
  title={SPRD: Schema-guided Stepwise, Reverse, and Contrastive Distillation for Low-resource Agricultural Information Extraction},
  author={},
  year={2026}
}
```

Related work:

```text
Distilling Step-by-Step: rationale as intermediate supervision
RevThink: backward/reverse reasoning as auxiliary training
QCRD: quality-guided contrastive rationale distillation
Knowledge Purification: optional multi-teacher rationale conflict mitigation
```
