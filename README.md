# SPRD: Schema-aware Purified Rationale Distillation for Low-resource Agricultural Information Extraction

面向杂粮育种领域的 **Schema-aware 净化证据蒸馏** 信息抽取框架。

> **核心论点**: 通用 rationale 蒸馏（如 CoT）不适合直接用于信息抽取。SPRD 将 rationale 改造为 schema-aware evidence，通过验证、净化和 hard-negative learning，让 LLM 蒸馏真正服务于低资源 IE。

---

## 1. Task Overview

**目标**: 从农业/育种文献中抽取结构化信息（实体 + 关系）。

- **NER**: 识别 12 种实体类型（CROP, VAR, GENE, QTL, TRT, BM 等）
- **RE**: 抽取 6 种关系类型（CON, USE, HAS, AFF, OCI, LOI）
- **Pipeline RE**: NER 和 RE 分开训练，RE 输入包含 gold entities

**数据规模**: ~1000 条训练样本，属于低资源设置。

---

## 2. Motivation

| 问题 | 原因 | SPRD 解决方案 |
|------|------|--------------|
| 通用 CoT 不适合 IE | CoT 关注推理过程，IE 需要 span 边界和 schema 合法性 | Module A: IE-specific evidence |
| LLM 生成的证据可能有错 | 幻觉实体、边界模糊、schema 违反 | Module B: 判别式验证 |
| 单教师证据质量不稳定 | 不同 LLM 对同一文本的判断可能冲突 | Module C: 多教师净化（可选） |
| RE 需要更强的判别能力 | 正确/错误关系的区别微妙 | Module D: Schema-valid hard negatives + Candidate-level Contrastive |

---

## 3. Method: SPRD

```
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 1: SPRD 数据增强                        │
│                                                                  │
│  原始标注 (1000条)                                                │
│       │                                                          │
│       ├──→ Module A: Schema-aware Evidence (← Distilling SbS)    │
│       │    LLM 生成 IE-specific 结构化证据                        │
│       │    [ENTITY] Rht-B1 [TYPE] GENE                           │
│       │    [EVIDENCE_SPAN] Rht-B1                                │
│       │    [CONTEXT_TRIGGER] semi-dwarfing gene                  │
│       │    [BOUNDARY_REASON] complete gene name                  │
│       │    [SCHEMA_NOTE] GENE type entity                        │
│       │                                                          │
│       ├──→ Module B: Discriminative Verification (← RevThink)    │
│       │    判别式验证: 候选是否被原文支持?                         │
│       │    [SUPPORTED] Yes/No + [EVIDENCE] + [ERROR_TYPE]        │
│       │                                                          │
│       ├──→ Module C: Schema-aware Purification (可选)             │
│       │    多教师候选 → 四层净化 → purified evidence              │
│       │    (← Knowledge Purification)                            │
│       │                                                          │
│       └──→ Module D: Hard Negative + Candidate Contrastive       │
│            Schema-valid hard negatives + teacher conflicts        │
│            Candidate-level pairwise ranking (← QCRD)             │
│                                                                  │
│  输出: 净化证据 + 验证结果 + hard negatives + contrastive pairs   │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 2: 多任务联合训练                        │
│                                                                  │
│  学生模型同时学习 (按 task_type 区分权重):                        │
│                                                                  │
│  NER (prediction-dominant):                                      │
│    L = 0.85·L_pred + 0.10·L_evidence + 0.05·L_verify            │
│                                                                  │
│  RE (balanced + contrastive):                                    │
│    L = 0.60·L_pred + 0.20·L_evidence + 0.10·L_verify            │
│        + 0.15·L_contrastive                                      │
│                                                                  │
│  Hard negatives: 隔离，不进入主任务 CE loss                       │
│  Verify: verify_ner / verify_re 分别使用对应 gamma 权重           │
│  Contrastive: RE 两级 — rationale-level (自对抗) + candidate-level│
│               (teacher conflict pairs, pos/neg 分离输入)          │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 3: Rationale-free Inference             │
│                                                                  │
│  测试时只输出实体和关系，不输出 evidence/rationale                │
│  输入文本 ──→ NER 模型 ──→ 实体列表                              │
│  输入文本 + 实体列表 ──→ RE 模型 ──→ 关系三元组                   │
│  (evaluate.py 自动检测 LoRA adapter 并加载 base model)            │
└─────────────────────────────────────────────────────────────────┘
```

### 3.1 Module A: Schema-aware Evidence Distillation

> 来源: [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301)，但将泛化 CoT 改造为 IE-specific 证据。

**论文迁移**:
- Distilling Step-by-Step 的核心是 `label prediction + rationale generation` 多任务训练
- SPRD 将 rationale 改造为 schema-aware evidence，推理时不需要 evidence
- 任务: `predict_*` (主任务) + `explain_*` (evidence 生成) + `forward_*` (前向推理)

**NER 证据格式:**
```
[ENTITY] Rht-B1
[TYPE] GENE
[EVIDENCE_SPAN] Rht-B1
[CONTEXT_TRIGGER] semi-dwarfing gene
[BOUNDARY_REASON] complete gene name with species prefix
[SCHEMA_NOTE] GENE type - named gene symbol
```

**RE 证据格式:**
```
[HEAD] 晋谷21号 ([TYPE] VAR)
[RELATION] USE
[TAIL] 杂交育种 ([TYPE] BM)
[EVIDENCE_SENTENCE] 晋谷21号采用杂交育种方法选育而成
[TRIGGER] 采用
[SCHEMA] VAR-USE-BM: 品种采用育种方法
[HEAD_ROLE] 品种
[TAIL_ROLE] 育种方法
```

**实现要点**:
- Schema 动态注入: `format_relation_schema(schema)` + `format_entity_types(schema)`
- 证据解析: `parse_evidence_entities()` / `parse_evidence_relations()` 使用 block-splitting 正确提取所有辅助字段
- Purified evidence 保留 teacher 生成的 evidence/trigger/role，不退化为模板

### 3.2 Module B: Discriminative Verification

> 来源: [RevThink](https://arxiv.org/abs/2411.19865) 的反向验证思想，但改为判别式验证（不生成新文本）。

**论文迁移**:
- RevThink 原始方法: `Q→Rf, Q→Qb, Qb→Rb` 多任务训练
- SPRD 迁移为: `text + candidate → supported/unsupported + evidence + error_type`
- 这是 IE 版本的反向一致性验证

```
原始文本 + 候选(含正确+错误) ──→ LLM 判断每个候选 ──→ [SUPPORTED] Yes/No + [EVIDENCE] + [ERROR_TYPE]
```

**验证输出解析**: 使用 `re.DOTALL` + `\n\[` lookahead 确保多行 evidence 正确提取。

**verify 权重区分**:
- `verify_ner`: 使用 `ner_gamma` (0.05)
- `verify_re`: 使用 `re_gamma` (0.10)

### 3.3 Module C: Schema-aware Multi-teacher Purification

> 来源: [Knowledge Purification](https://arxiv.org/abs/2602.01064)，多教师输出 + 四层净化 + hard/soft 分层评分。

**论文迁移**:
- Knowledge Purification 核心: 多个 teacher rationales 合成一个 purified rationale 再蒸馏
- SPRD 迁移为: 多教师 IE evidence/candidates → schema-aware purification → consolidated supervision

**核心思想**: 多个教师独立生成 evidence 和 verification，Module C 将它们净化为一份 consolidated supervision 再蒸馏给学生。

| 净化层 | 约束类型 | 规则 | 作用 |
|--------|---------|------|------|
| Layer 1: 文本可定位 | 硬约束 | 实体必须是原文连续 span | 过滤幻觉 |
| Layer 2: Schema 合法 | 硬约束 | 关系满足 `allowed_patterns`（一关系多组合） | 过滤非法组合 |
| Layer 3: 多教师一致 | 软评分 | 多数教师同意，按同意比例打分 | 过滤噪声 |
| Layer 4: Gold 优先 | 硬约束 | 不覆盖人工标注 | 保护监督信号 |

**Schema 分层**:
- **硬约束**: 实体/关系类型必须合法，span 必须可定位，gold 不能被覆盖
- **软约束**: 类型组合评分、触发词匹配、教师一致性——用于打分排序，不直接丢弃

**Schema-invalid 负样本**: Layer 2 过滤掉的关系不会被丢弃，而是作为 Module D 的 `schema-invalid hard negative` 用于对比学习。

**多教师消融**:
```
Single Teacher → Multi-sample (同模型不同温度) → Multi-teacher Raw → Multi-teacher Purified
```

**多教师安全保障**: `multi_teacher` 模式强制要求至少 2 个可用 teacher API，避免静默退化为单教师。

### 3.4 Module D: Quality-guided Contrastive RE Learning

> 来源: [QCRD](https://arxiv.org/abs/2405.13014)，但做三个改进: RE 聚焦、schema-aware negatives、candidate-level pairwise ranking。

**论文迁移**:
- QCRD 核心: positive/negative rationale + self-adversarial negatives + quality-guided contrastive
- SPRD 迁移为两级对比学习:
  1. **Rationale-level**: text → forward_reasoning，自对抗快照高温采样
  2. **Candidate-level**: text + candidate → supported/unsupported，teacher conflict pairs

**负样本分类**（三类）:

| 类型 | 定义 | 示例 | 用途 |
|------|------|------|------|
| Schema-invalid | 类型组合本身非法 | VAR-HAS-BM（HAS 要求 tail 为 TRT） | Schema 边界学习 |
| Schema-valid unsupported | 类型组合合法，但文本不支持 | VAR-HAS-抗倒伏，但文本未说该品种有此性状 | 证据判别学习 |
| Teacher conflict | 多教师对同一 span/pair 给出不同标签 | 教师 A: TRT，教师 B: ABS | 易混标签区分 |

**Candidate-level Contrastive** (QCRD IE 迁移):
```
Positive: text + correct_candidate → [SUPPORTED] Yes
Negative: text + wrong_candidate   → [SUPPORTED] No
L_rank = max(0, margin - s_pos + s_neg)
```

正负样本使用**不同的 candidate input**（不同关系），而非仅在 target 端区分。

**损失函数**: Pairwise ranking:
```
L_contrastive = max(0, margin - s_pos + s_neg)
```

**负样本来源**: 早期学生快照高温采样（自对抗）+ 多教师冲突（Module C 输出）。

---

## 4. 训练目标

### 数据流

```
原始样本 (gold labels)
  → 按 (text, task_type) 展开: 有实体 → NER 样本, 有关系 → RE 样本
  → predict + explain + forward 任务

增强样本 (is_consistent=True)
  → purified_evidence 作为 explain/forward 训练目标
  → verify_examples 展开为 verify_ner / verify_re 任务
  → contrastive_candidates 用于 Module D 对比学习
  → cl_cand_pos_input / cl_cand_neg_input 用于 candidate-level contrastive

硬负样本 (is_hard_negative=True)
  → 不进入 predict/explain/forward loss
  → 进入 verify loss (判断为 unsupported)
```

### 任务类型

| 任务 | 输入 | 输出 | 作用 |
|------|------|------|------|
| `predict_ner/re` | text | 实体/关系 | 主任务 |
| `explain_ner/re` | text | purified evidence | 证据蒸馏 |
| `forward_ner/re` | text | purified evidence | 前向推理 |
| `verify_ner/re` | text + candidate | supported/unsupported | 候选验证 |
| `contrastive` | text | evidence (ranking) | Rationale-level 对比学习 |
| `candidate_contrastive` | text + candidate | supported/unsupported | Candidate-level 对比学习 |

### 数据质量过滤

| 层级 | 规则 | 作用 |
|------|------|------|
| 硬负隔离 | `is_hard_negative=True` 进 verify loss，不进 predict | 防止错误解释污染 |
| 一致性过滤 | `is_consistent=True` 才合并增强字段 | 只用验证通过的增强 |
| 质量门槛 | `forward_reasoning` < 20 字符的跳过 | 过滤空洞/截断证据 |
| Schema 评分 | 多教师净化用 hard/soft 分层评分 | 不因 schema 过窄误杀 |
| SPRD 增强检查 | `sprd.enabled=true` 时 `augmented_path` 必须存在 | 避免静默退化为无增强训练 |

---

## 5. Experiments

### 5.1 Legacy DistillVeri Results

以下结果来自旧版 DistillVeri 实验（前向推理 + 反向验证，非 SPRD 完整框架），作为 baseline 参考。

**Vanilla Baseline**（标准微调，无增强）:

| 学生模型 | NER F1 | RE F1 | Avg F1 |
|---------|--------|-------|--------|
| flan-t5-base | 0.275 | 0.068 | 0.172 |
| Qwen2.5-7B (LoRA) | 0.617 | 0.484 | 0.551 |

**DistillVeri**（前向推理 + 反向验证增强）:

| 学生模型 | NER F1 | RE F1 | Avg F1 |
|---------|--------|-------|--------|
| flan-t5-base | 0.331 | 0.336 | 0.223 |
| flan-t5-large (全量) | 0.210 | 0.155 | 0.092 |
| flan-t5-large (LoRA) | 0.495 | 0.364 | 0.315 |
| Qwen2.5-7B (LoRA) | 0.641 | 0.431 | 0.536 |

**DistillVeri + Contrastive**:

| 学生模型 | NER F1 | RE F1 | Avg F1 |
|---------|--------|-------|--------|
| flan-t5-base | 0.298 | 0.327 | 0.214 |
| **flan-t5-large (LoRA)** | **0.648** | **0.404** | **0.424** |
| Qwen2.5-7B (LoRA) | 0.566 | 0.470 | 0.518 |

**Qwen2.5-7B 消融汇总**:

| 方法 | NER F1 | RE F1 | Avg F1 |
|------|--------|-------|--------|
| Vanilla Baseline | 0.617 | 0.484 | 0.551 |
| DistillVeri | 0.641 | 0.431 | 0.536 |
| DistillVeri + Contrastive | 0.566 | 0.470 | 0.518 |
| DistillVeri + CODI + Contrastive | 0.591 | 0.454 | 0.523 |

**观察**: Qwen7B 的 Vanilla Baseline (0.551) 高于所有蒸馏方法，说明旧版蒸馏策略对大模型无收益。SPRD 通过更干净的证据和隔离硬负样本来解决这个问题。

### 5.2 SPRD Results

SPRD 完整框架实验待补充。配置: `configs/qwen7b_sprd.yaml`。

> **模型路径说明**: SPRD 完整框架（Module A+B+C+D、task-specific weights、candidate-level contrastive）仅在 CausalLM 路径（Qwen2.5-7B LoRA）下完整支持。T5/Seq2Seq 路径作为 legacy baseline 对比，不包含 verify_ner/verify_re 拆分、candidate-level contrastive 和 SPRD per-task weights。论文中 T5 结果应标注为 auxiliary comparison，非完整 SPRD 实现。

### 5.3 Ablation Plan

| 消融 | 配置 | 验证目标 |
|------|------|---------|
| Evidence only | Module A | 证据质量 vs 通用 CoT |
| + Verification | A + B | 验证是否过滤噪声 |
| + Purification | A + B + C | 多教师净化增益 |
| + Contrastive | A + B + C + D | Hard negative + candidate contrastive 对 RE 的帮助 |

---

## 6. Implementation

### 环境配置

```bash
conda create -n uie-distill python=3.10 -y
conda activate uie-distill
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers datasets peft accelerate sentencepiece protobuf openai pyyaml tqdm rouge-score nltk
```

### Step 1: SPRD 数据增强

```bash
# 单教师增强 (Module A + B + D)
python src/augment_sprd.py \
  --dataset_path dataset/train.json \
  --output_path dataset/train_augmented_sprd.json \
  --config configs/schema.yaml \
  --mode single_teacher

# 多教师增强 (Module A + B + C + D)
python src/augment_sprd.py \
  --dataset_path dataset/train.json \
  --output_path dataset/train_augmented_sprd.json \
  --config configs/schema.yaml \
  --teachers_config configs/teachers.yaml \
  --mode multi_teacher

# 多采样增强 (同模型不同温度)
python src/augment_sprd.py \
  --dataset_path dataset/train.json \
  --output_path dataset/train_augmented_sprd.json \
  --config configs/schema.yaml \
  --teachers_config configs/teachers.yaml \
  --mode multi_sample
```

**配置说明**:
- `configs/schema.yaml`: 实体/关系类型定义 + `allowed_patterns`（一关系多组合）
- `configs/teachers.yaml`: 教师池配置（多 provider / 多温度）
- Schema 自动推导: 从 `dataset/train.json` 推导实际出现的类型组合，与 YAML 配置合并
- 多教师安全保障: `multi_teacher` 模式强制要求至少 2 个可用 teacher API

生成内容:
- Module A: Schema-aware 结构化证据（保留 teacher evidence/trigger/role 字段）
- Module B: 判别式验证结果（verify_examples，使用 block-splitting 解析）
- Module C: 多教师净化输出（purified_evidence + contrastive_candidates）
- Module D: Schema-valid hard negatives + teacher conflict negatives + candidate-level contrastive pairs

### Step 2: SPRD 训练

```bash
# Qwen2.5-7B + SPRD (推荐)
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29501 \
  src/train.py --config configs/qwen7b_sprd.yaml
```

**SPRD 主配置 (`configs/qwen7b_sprd.yaml`):**
```yaml
model:
  name: /public/home/huzhiwei/Code/model_weights/Qwen2.5-7B-Instruct
  max_input_length: 256
  max_output_length: 512
training:
  mode: combined
  pipeline_re: true
  learning_rate: 1e-4
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 8
  num_epochs: 10
  bf16: true
  gradient_checkpointing: true
lora:
  use_lora: true
  r: 32
  alpha: 64
  target_modules: q_proj,v_proj,k_proj,o_proj
sprd:
  enabled: true
  ner_alpha: 0.85
  ner_beta: 0.10
  ner_gamma: 0.05
  re_alpha: 0.60
  re_beta: 0.20
  re_gamma: 0.10
contrastive:
  enabled: true
  lambda: 0.15
  margin: 0.5
  temperature: 1.5
  sample_interval: 100
schema:
  config_path: configs/schema.yaml
```

**训练安全保障**:
- `sprd.enabled=true` 时，如果 `augmented_path` 不存在会直接报错，避免静默退化
- `CausalLMDataCollator` 自动排除 `cl_cand_*` 等辅助字段，防止 forward 报错
- `verify_ner` / `verify_re` 分别使用 `ner_gamma` / `re_gamma` 权重
- Candidate-level contrastive 正负样本使用不同 candidate input

### Step 3: 评估

```bash
# Standalone 评估 (推荐，支持 LoRA adapter)
python src/evaluate.py \
  --model_path output_sprd/final \
  --dataset_path dataset/test.json \
  --output_path output_sprd/test_results.json \
  --pipeline_re --model_type causal
```

**评估要点**:
- `evaluate.py` 自动检测 LoRA adapter（`adapter_config.json`），加载 base model + PeftModel
- CausalLM 生成后自动裁掉 prompt tokens
- Pipeline RE 评估时输入 gold entities
- 正式结果以 `evaluate.py` 为准，不建议使用 `trainer.evaluate(test)`

### Step 4: Baselines (可选)

```bash
bash run_baselines.sh  # 运行所有 baselines
```

---

## 7. 数据标注体系

### 实体类型 (12 种)

| 标签 | 含义 | 示例 |
|------|------|------|
| CROP | 作物 | 谷子 |
| VAR | 品种 | 晋谷21 |
| TRT | 表型/农艺/品质/产量/形态/抗性/生理性状 | 株高、千粒重、抗倒伏性 |
| GST | 生育时期 | 出苗期、拔节期 |
| GENE | 基因 | Waxy |
| QTL | 数量性状位点 | qPH3.1 |
| MRK | 分子标记 | SSR-Xgwm20 |
| CHR | 染色体 | Chr1 |
| BM | 育种方法 | 杂交育种 |
| CROSS | 亲本/杂交组合 | A×B |
| ABS | 非生物胁迫 | 干旱胁迫 |
| BIS | 生物胁迫 | 螟虫、蚜虫 |

### 关系类型 (6 种，一关系多组合)

关系类型只有 6 种（CON, USE, HAS, AFF, OCI, LOI），但每种关系通过 `allowed_patterns` 支持多种实体类型组合。例如 AFF（影响）关系允许 `ABS/BIS/GENE/MRK/QTL → TRT`。

**Schema 配置** (`configs/schema.yaml`):
```yaml
relation_types:
  AFF:
    name: affects
    allowed_patterns:
      - head: [ABS, BIS]      # 胁迫影响性状
        tail: [TRT]
      - head: [GENE, MRK, QTL]  # 基因/标记/QTL影响性状
        tail: [TRT]
    triggers: ["影响", "调控", "关联", "控制", "导致"]
```

**三层 Schema**:
| 层级 | 内容 | 约束类型 |
|------|------|---------|
| Level 1 | 标签集合 (12 实体 + 6 关系) | 硬约束 |
| Level 2 | `allowed_patterns` (一关系多组合) | 硬约束 |
| Level 3 | 触发词、训练集频次 | 软评分 |

**Schema 自动推导**: 运行数据增强时，`load_schema()` 会自动扫描训练数据，提取所有实体类型、关系类型以及每种关系下的合法 (head_type, tail_type) 组合，与 `configs/schema.yaml` 合并。

**优先级**: YAML 配置 > 数据推导 > 默认值。

| 标签 | 含义 | allowed_patterns | 示例 |
|------|------|-----------------|------|
| CON | 包含 | VAR/CROSS → CROP | 晋谷21号属于谷子 |
| USE | 采用 | VAR/CROP/CROSS → BM | 晋谷21号采用杂交育种 |
| HAS | 具有 | VAR/CROP/CROSS → TRT | 晋谷21号具有抗倒伏 |
| AFF | 影响 | ABS/BIS → TRT, GENE/MRK/QTL → TRT | 干旱胁迫影响产量 |
| OCI | 发生于 | TRT/ABS/BIS → GST | 千粒重测定于成熟期 |
| LOI | 定位于 | MRK/QTL/GENE → CHR/QTL | SSR定位于Chr2 |

> 实际数据集中 6 种关系共包含约 180 种合法的实体类型组合。自动推导 + `allowed_patterns` 确保不遗漏。

---

## 8. 项目结构

```
SPRD/
├── configs/
│   ├── qwen7b_sprd.yaml          # SPRD 主配置 (推荐)
│   ├── schema.yaml               # Schema 定义 (实体/关系/allowed_patterns/触发词)
│   ├── teachers.yaml             # 多教师池配置 (provider/model/temperature)
│   ├── t5_large_contrastive.yaml # T5-large + LoRA + 对比学习
│   ├── qwen7b_vanilla.yaml       # Vanilla baseline
│   └── ...                       # 其他 legacy 配置
├── dataset/
│   ├── train.json                # 原始训练数据 (1000 条)
│   ├── val.json                  # 验证集 (400 条)
│   └── test.json                 # 测试集 (600 条)
├── prompts/
│   ├── schema_evidence.py        # Module A+B+C+D 提示词 (动态 schema 注入)
│   ├── forward_reasoning.py      # 前向推理 prompt
│   ├── backward_question.py      # 反向问题 prompt
│   ├── backward_reasoning.py     # 反向推理 prompt
│   └── consistency_check.py      # 一致性检查 prompt
├── src/
│   ├── augment_sprd.py           # SPRD 数据增强 (Module A+B+C+D)
│   ├── schema.py                 # Schema 模块 (多模式验证 + 硬/软约束)
│   ├── teacher_clients.py        # 多教师 API 客户端 (multi_teacher 至少 2 个)
│   ├── purification.py           # Module C: 四层净化 (block-splitting 解析)
│   ├── model_utils.py            # SPRDTrainer + 对比学习 + candidate-level contrastive
│   ├── train.py                  # 训练脚本 (SPRD 增强检查 + task-specific 权重)
│   ├── evaluate.py               # 评估脚本 (支持 LoRA adapter)
│   ├── metrics.py                # IE 指标计算 (per-type + sample_id)
│   └── utils.py                  # 工具函数
└── scripts/
    └── augment.sh / train_combined.sh / evaluate.sh
```

---

## 9. Related Work (论文定位)

| 方法 | 与 SPRD 的关系 | 论文位置 |
|------|---------------|---------|
| Distilling Step-by-Step | Module A 的来源，但 SPRD 用 IE-specific evidence 替代 CoT | 核心引用 |
| RevThink | Module B 的灵感，但 SPRD 用判别式验证替代反向文本生成 | 核心引用 |
| Knowledge Purification | Module C 的来源，SPRD 将其改造为 schema-aware IE purification | 核心引用 |
| QCRD | Module D 的来源，SPRD 改用 candidate-level pairwise ranking + RE 聚焦 | 核心引用 |
| Beyond Answers / TinyLLM | 多教师蒸馏背景 | Related Work |
| TwT | Rationale-free inference 的动机 | Related Work |
| CODI | 隐空间蒸馏，低资源 IE 下未显示增益 | 附录或负结果 |

---

## 10. 关键发现

1. **LoRA 解决过拟合**: Large 全量微调 Avg F1=0.092，LoRA 提升至 0.315 (+242%)
2. **对比学习对 RE 有效**: Large 模型 RE F1 从 0.364 提升至 0.404 (+11%)
3. **任务特定权重**: NER 以预测为主 (α=0.85)，RE 更重 evidence (β=0.20) 和对比学习 (λ=0.15)
4. **硬负样本必须隔离**: 错误解释混入 explain/forward 会污染证据学习
5. **增强数据质量过滤**: 低质量证据（截断、空洞）需设长度门槛
6. **左 padding 关键**: Causal LM 评估必须使用左 padding，否则批量生成结果完全错误
7. **CODI 未带来收益**: 隐空间蒸馏在低资源 IE 下效果有限，Avg F1 低于 Vanilla
8. **类别不均衡**: BM/GST/BIS/OCI F1=0，训练样本极少

---

## 引用

```bibtex
@article{sprd,
  title={SPRD: Schema-aware Purified Rationale Distillation for Low-resource Agricultural Information Extraction},
  author={},
  year={2026}
}
```

## 致谢

- [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301) — 多任务蒸馏，rationale 作为输出监督
- [RevThink](https://arxiv.org/abs/2411.19865) — 反向验证蒸馏
- [QCRD](https://arxiv.org/abs/2405.13014) — 质量引导对比蒸馏
- [Knowledge Purification](https://arxiv.org/abs/2602.01064) — 多教师净化 (ICLR 2026)
- [DeepSeek](https://deepseek.com/) — 教师模型 API
