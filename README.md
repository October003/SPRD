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
| RE 需要更强的判别能力 | 正确/错误关系的区别微妙 | Module D: Schema-valid hard negatives |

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
│       │    [SUPPORTED] Yes/No + [ERROR_TYPE]                     │
│       │                                                          │
│       ├──→ Module C: Schema-aware Purification (可选)             │
│       │    多教师候选 → 四层净化                                  │
│       │    (← Knowledge Purification)                            │
│       │                                                          │
│       └──→ Module D: Hard Negative Generation (← QCRD)           │
│            Schema-valid hard negatives for RE                     │
│                                                                  │
│  输出: 净化证据 + 验证结果 + hard negatives                       │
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
│  Contrastive: 仅 RE，自对抗 (早期快照高温采样) + ranking loss     │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 3: Rationale-free Inference             │
│                                                                  │
│  测试时只输出实体和关系，不输出 evidence/rationale                │
│  输入文本 ──→ NER 模型 ──→ 实体列表                              │
│  输入文本 + 实体列表 ──→ RE 模型 ──→ 关系三元组                   │
└─────────────────────────────────────────────────────────────────┘
```

### 3.1 Module A: Schema-aware Evidence Distillation

> 来源: [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301)，但将泛化 CoT 改造为 IE-specific 证据。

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
```

### 3.2 Module B: Discriminative Verification

> 来源: [RevThink](https://arxiv.org/abs/2411.19865) 的反向验证思想，但改为判别式验证（不生成新文本）。

```
原始文本 + 候选(含正确+错误) ──→ LLM 判断每个候选 ──→ supported/unsupported + error_type
```

### 3.3 Module C: Schema-aware Purification（可选）

> 来源: [Knowledge Purification](https://arxiv.org/abs/2602.01064)，多教师候选 + 四层净化。

| 净化层 | 规则 | 作用 |
|--------|------|------|
| Layer 1: 文本可定位 | 实体必须是原文连续 span | 过滤幻觉 |
| Layer 2: Schema 合法 | 关系满足类型约束 | 过滤非法组合 |
| Layer 3: 多教师一致 | 多数教师同意 | 过滤噪声 |
| Layer 4: Gold 优先 | 不覆盖人工标注 | 保护监督信号 |

**当前状态**: 代码已实现（`src/purification.py`），但尚未跑多教师消融实验。论文中需补充:
```
Single Teacher → Multi-teacher Raw → Multi-teacher Purified
```
的消融对比，否则 Module C 只能作为设计动机。

### 3.4 Module D: Quality-guided Contrastive RE Learning

> 来源: [QCRD](https://arxiv.org/abs/2405.13014)，但做三个改进: RE 聚焦、schema-valid negatives、pairwise ranking。

**负样本分类**（严格区分两类）:

| 类型 | 定义 | 示例 | 用途 |
|------|------|------|------|
| Schema-violation | 类型组合本身非法 | VAR-HAS-BM（HAS 要求 VAR→TRT） | Schema 学习 |
| Schema-valid unsupported | 类型组合合法，但文本不支持 | VAR-HAS-TRT，但文本未说该品种有该性状 | 对比学习 |

**对比学习只用第二类**（schema-valid unsupported），因为:
- Schema-violation 可以通过规则过滤，不需要对比学习
- Schema-valid unsupported 需要语义判别能力，是 RE 的核心难点

**损失函数**: Pairwise ranking（替代不稳定的 MinMax）:
```
L_contrastive = max(0, margin - s_pos + s_neg)
```

**负样本来源**: 自对抗生成（早期学生快照高温采样），而非预计算的 hard negatives。

---

## 4. 训练目标

### 数据流

```
原始样本 (gold labels) → predict + explain + forward + backward 任务
增强样本 (is_consistent=True) → 合并增强字段到原始样本
硬负样本 (is_hard_negative=True) → 从训练集中排除
```

### 硬负样本处理策略

硬负样本 **不参与训练**:
- 它们的 `entities` 是 gold（正确），`forward_reasoning` 是错误解释
- 混入 predict: 与原始样本重复（无额外信号）
- 混入 explain/forward: 错误解释污染证据学习
- 自对抗对比学习会动态生成负样本，无需预计算

### 数据质量过滤

| 层级 | 规则 | 作用 |
|------|------|------|
| 硬负隔离 | `is_hard_negative=True` 的样本排除 | 防止错误解释污染 |
| 一致性过滤 | `is_consistent=True` 才合并增强字段 | 只用验证通过的增强 |
| 质量门槛 | `forward_reasoning` < 20 字符的跳过 | 过滤空洞/截断证据 |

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

### 5.3 Ablation Plan

| 消融 | 配置 | 验证目标 |
|------|------|---------|
| Evidence only | Module A | 证据质量 vs 通用 CoT |
| + Verification | A + B | 验证是否过滤噪声 |
| + Purification | A + B + C | 多教师净化增益 |
| + Contrastive | A + B + C + D | Hard negative 对 RE 的帮助 |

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
  --config configs/qwen7b_sprd.yaml

# 多教师增强 (Module A + B + C + D)
python src/augment_sprd.py \
  --dataset_path dataset/train.json \
  --output_path dataset/train_augmented_sprd.json \
  --config configs/qwen7b_sprd.yaml \
  --multi_teacher
```

Schema 自动推导: 增强脚本会自动从 `dataset/train.json` 推导实体类型、关系类型和合法类型组合。如需覆盖，在 `--config` 的 `schema` 段自定义。

生成内容:
- Module A: Schema-aware 结构化证据
- Module B: 判别式验证结果
- Module D: Schema-valid hard negatives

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
```

### Step 3: 评估

```bash
python src/evaluate.py \
  --model_path output_sprd/final \
  --dataset_path dataset/test.json \
  --output_path output_sprd/test_results.json \
  --pipeline_re --model_type causal
```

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
| TRT | 性状 | 株高、千粒重 |
| GST | 生育时期 | 出苗期、拔节期 |
| GENE | 基因 | Waxy |
| QTL | 数量性状位点 | qPH3.1 |
| MRK | 分子标记 | SSR-Xgwm20 |
| CHR | 染色体 | Chr1 |
| BM | 育种方法 | 杂交育种 |
| CROSS | 亲本/杂交组合 | A×B |
| ABS | 非生物胁迫 | 干旱胁迫 |
| BIS | 生物胁迫 | 螟虫、蚜虫 |

### 关系类型 (6 种，Schema 自动推导)

关系类型本身只有 6 种（CON, USE, HAS, AFF, OCI, LOI），但每种关系允许的实体类型组合远不止 6 种。例如 AFF（影响）关系有 36 种合法的 (head_type, tail_type) 组合，LOI 有 37 种，CON 有 38 种。

**Schema 自动推导**: 运行数据增强时，`derive_schema_from_data()` 会自动扫描训练数据，提取所有实体类型、关系类型以及每种关系下的合法 (head_type, tail_type) 组合。无需手动列举——数据中有多少种组合，就自动支持多少种。

**优先级**: 配置文件 > 数据推导 > 空默认值。如果配置文件的 `schema` 段有定义，优先使用配置；否则从训练数据自动推导。

| 标签 | 含义 | 示例组合 (部分) | 示例 |
|------|------|-----------------|------|
| CON | 包含 | VAR→CROP, GENE→GENE, MRK→QTL ... | 晋谷21号属于谷子 |
| USE | 采用 | VAR→BM, CROP→BM, GENE→BM ... | 晋谷21号采用杂交育种 |
| HAS | 具有 | VAR→TRT, CROP→TRT, VAR→ABS ... | 晋谷21号具有抗倒伏 |
| AFF | 影响 | ABS→TRT, GENE→TRT, BIS→TRT ... | 干旱胁迫影响产量 |
| OCI | 发生于 | TRT→GST, ABS→GST, GENE→GST ... | 千粒重测定于成熟期 |
| LOI | 定位于 | MRK→CHR, QTL→CHR, GENE→CHR ... | SSR定位于Chr2 |

**自定义 Schema** (可选): 在配置文件的 `schema` 段覆盖自动推导结果:
```yaml
schema:
  entity_types: [CROP, VAR, GENE, ...]     # 按数据集定义
  relation_types: [CON, USE, HAS, ...]     # 按数据集定义
  relation_constraints:                     # 每种关系允许的 head/tail 类型
    CON:
      head: [VAR, GENE]
      tail: [CROP, GENE, CHR]
    # ... 添加更多关系约束
```

> **注意**: 上表仅列出部分组合示例。实际数据集（如 MGBIE）中 6 种关系共包含约 180 种合法的实体类型组合，远超手动列举的 15 种。自动推导确保不遗漏。

---

## 8. 项目结构

```
UIE-Distillation/
├── configs/
│   ├── qwen7b_sprd.yaml          # SPRD 主配置 (推荐)
│   ├── t5_large_contrastive.yaml  # T5-large + LoRA + 对比学习
│   ├── qwen7b_vanilla.yaml        # Vanilla baseline
│   └── ...                        # 其他 legacy 配置
├── dataset/
│   ├── train.json                 # 原始训练数据 (1000 条)
│   ├── val.json                   # 验证集 (400 条)
│   └── test.json                  # 测试集 (600 条)
├── prompts/
│   └── schema_evidence.py         # Module A+B 提示词
├── src/
│   ├── augment_sprd.py            # SPRD 数据增强 (Module A+B+D)
│   ├── purification.py            # Module C: 四层净化
│   ├── model_utils.py             # SPRDTrainer + 对比学习
│   ├── train.py                   # 训练脚本
│   ├── evaluate.py                # 评估脚本
│   └── metrics.py                 # IE 指标计算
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
| QCRD | Module D 的来源，SPRD 改用 pairwise ranking + RE 聚焦 | 核心引用 |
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
