# Project Structure Cleanup Plan

This project currently has three method lines:

1. `legacy_grounded_id_v1`: old Stage-2 Grounded-ID / set-generation baseline.
2. `pair_re`: current main Pair-RE multi-task method.
3. `save_scl`: SAVE-SCL extension on top of Pair-RE + verified evidence.

The recommended cleanup should preserve runnable experiments and avoid deleting
large model artifacts until their eval reports are confirmed.

## Recommended Layout

```text
Distill/
├── README.md
├── PROJECT_STRUCTURE_PLAN.md
├── dataset/
│   ├── raw/
│   │   ├── train.json
│   │   ├── val.json
│   │   └── test.json
│   └── evidence/
│       └── train_stage1_strict_v6_audit.json
├── methods/
│   ├── legacy_grounded_id_v1/
│   │   ├── build_data.py
│   │   ├── data_loader.py
│   │   ├── evaluate.py
│   │   ├── train.py
│   │   ├── stage2_v2_protocol.py
│   │   ├── schema_sprd_simple.json
│   │   └── configs/
│   ├── pair_re/
│   │   ├── build_stage2_pair_re_data.py
│   │   ├── data_loader_stage2_pair_re.py
│   │   ├── evaluate_stage2_pair_re.py
│   │   ├── evaluate_stage2_pair_re_vllm.py
│   │   ├── stage2_pair_re_protocol.py
│   │   ├── train_stage2_pair_re.py
│   │   ├── schema_sprd_stage1_simple_v6.json
│   │   └── configs/
│   └── save_scl/
│       ├── generate_save_scl_negative_evidence_vllm.py
│       ├── build_save_scl_data.py
│       ├── audit_save_scl_data.py
│       ├── data_loader_stage2_save_scl.py
│       ├── train_stage2_pair_re_save_scl.py
│       └── configs/
├── artifacts/
│   ├── processed_data/
│   │   └── pair_re/
│   ├── save_scl_data/
│   ├── checkpoints/
│   │   └── pair_re/
│   ├── merged_models/
│   │   └── pair_re/
│   └── evals/
│       └── pair_re/
└── archive/
    ├── legacy_scripts_cache/
    └── project_docs/
```

## Keep

- `README.md`
- `dataset/train.json`, `dataset/val.json`, `dataset/test.json`
- `dataset/train_stage1_strict_v6_audit.json`
- Current Pair-RE scripts:
  - `methods/pair_re/stage2_pair_re_protocol.py`
  - `methods/pair_re/build_stage2_pair_re_data.py`
  - `methods/pair_re/data_loader_stage2_pair_re.py`
  - `methods/pair_re/train_stage2_pair_re.py`
  - `methods/pair_re/evaluate_stage2_pair_re_vllm.py`
  - `methods/pair_re/schema_sprd_stage1_simple_v6.json`
  - current model configs under `methods/pair_re/configs/*.yaml`
- SAVE-SCL scripts:
  - `generate_save_scl_negative_evidence_vllm.py`
  - `build_save_scl_data.py`
  - `audit_save_scl_data.py`
  - `data_loader_stage2_save_scl.py`
  - `train_stage2_pair_re_save_scl.py`
- `artifacts/processed_data/pair_re/train_stage2_pair_re_v1.jsonl`
- `artifacts/processed_data/pair_re/train_stage2_pair_re_v1.report.json`
- final LoRA adapters and eval reports for experiments used in the paper.

## Archive Or Move Out Of Main Path

- `archive/project_docs/README.md.backup`
- legacy method scripts:
  - `methods/legacy_grounded_id_v1/build_data.py`
  - `methods/legacy_grounded_id_v1/data_loader.py`
  - `methods/legacy_grounded_id_v1/evaluate.py`
  - `methods/legacy_grounded_id_v1/train.py`
  - `methods/legacy_grounded_id_v1/stage2_v2_protocol.py`
  - `methods/legacy_grounded_id_v1/schema_sprd_simple.json`
  - `methods/legacy_grounded_id_v1/configs/*`
- non-primary eval variants:
  - `artifacts/evals/pair_re/eval_stage2_pair_re_gold_only_dp4`
  - `artifacts/evals/pair_re/eval_stage2_pair_re_gold_plus_evidence_dp4`
  - `artifacts/evals/pair_re/eval_stage2_pair_re_gold_only_qwen3_4b_fast`
  - tiny/incomplete eval dirs without `test_metrics.json`
- intermediate checkpoints if final adapter is already validated:
  - all `checkpoint-*` directories under `artifacts/checkpoints/pair_re/stage2_pair_re_*`

## Regenerate Instead Of Keep

- `methods/**/__pycache__/`
- `archive/legacy_scripts_cache/`
- old SAVE-SCL files generated before the hard-negative prompt fix:
  - `artifacts/save_scl_data/student_negative_evidence_raw.jsonl`
  - `artifacts/save_scl_data/train_save_scl_pairs.jsonl`

## Large Artifact Policy

Merged models dominate disk usage. Keep only merged models needed for vLLM eval
or reproduction. Prefer keeping LoRA `final/` adapters plus the external base
model path, then regenerate merged models when needed.

Largest current merged models:

- `artifacts/merged_models/pair_re/stage2_pair_re_gold_plus_evidence_qwen25_7b_merged`: about 15G
- Qwen3-4B merged models: about 7.6G each
- Qwen2.5-3B / Llama3.2-3B merged models: about 5.8G-6.0G each

## Suggested Cleanup Order

1. Legacy scripts have been moved into `methods/legacy_grounded_id_v1/`.
2. Current Pair-RE scripts have been moved into `methods/pair_re/`.
3. SAVE-SCL scripts have been moved into `methods/save_scl/`.
4. Processed data, evals, checkpoints, merged models, and SAVE-SCL data have been moved into `artifacts/`.
5. README commands and YAML paths have been updated.
6. Only after evaluation reports are copied, remove or archive duplicate merged models and intermediate checkpoints.
