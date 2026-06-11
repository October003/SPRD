#!/usr/bin/env python3
"""Loader for Stage-2 Grounded-ID V1 training and raw-gold validation/test.

Train input is built by ``build_stage2_v2_data.py``.
Validation/test remain the raw ``text/entities/relations`` datasets and are
converted in memory to NER prediction and oracle-candidate RE prediction tasks.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from stage2_v2_protocol import (
    EVIDENCE_TASKS,
    FORMAT_VERSION,
    PREDICT_TASKS,
    TASK_TYPES,
    TRAINING_MODES,
    build_candidates,
    build_ner_prompt,
    build_re_prompt,
    load_records,
    load_schema,
    ner_target,
    re_target,
    source_id_for_sample,
    validate_raw_sample,
)

try:
    from datasets import Dataset, DatasetDict
except ImportError:
    Dataset = None
    DatasetDict = None


def validate_train_record(record: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    record_id = str(record.get("id") or "<missing-id>")
    task_type = str(record.get("task_type") or "")
    if record.get("format_version") != FORMAT_VERSION:
        errors.append(f"{record_id}: wrong format_version {record.get('format_version')!r}")
    if task_type not in TASK_TYPES:
        errors.append(f"{record_id}: unsupported task_type {task_type!r}")
        return errors
    if not isinstance(record.get("source_text"), str) or not record.get("source_text"):
        errors.append(f"{record_id}: empty source_text")
    if not isinstance(record.get("model_input"), str) or not record.get("model_input"):
        errors.append(f"{record_id}: empty model_input")
    if not isinstance(record.get("target_text"), str) or not record.get("target_text"):
        errors.append(f"{record_id}: empty target_text")
    if task_type in PREDICT_TASKS:
        try:
            parsed = json.loads(record.get("target_text") or "")
        except json.JSONDecodeError as exc:
            errors.append(f"{record_id}: invalid JSON prediction target: {exc}")
            return errors
        if task_type == "ner_predict" and not isinstance(parsed.get("entities"), list):
            errors.append(f"{record_id}: ner_predict requires entities list")
        if task_type == "re_predict_oracle" and not isinstance(parsed.get("relations"), list):
            errors.append(f"{record_id}: re_predict_oracle requires relations list")
    else:
        if record.get("evidence_status") != "accepted":
            errors.append(f"{record_id}: evidence task must be accepted")
        if float(record.get("loss_weight", 0.0)) <= 0:
            errors.append(f"{record_id}: evidence task must have positive loss_weight")
    return errors


def include_record(record: Dict[str, Any], training_mode: str) -> bool:
    if training_mode == "gold_only":
        return record["task_type"] in PREDICT_TASKS
    if training_mode == "evidence_only":
        return record["task_type"] in EVIDENCE_TASKS
    if training_mode == "gold_plus_evidence":
        return record["task_type"] in TASK_TYPES
    raise ValueError(f"Unsupported training_mode: {training_mode!r}")


def trainer_example(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": record["id"],
        "source_id": record.get("source_id"),
        "raw_index": record.get("raw_index"),
        "task_type": record["task_type"],
        "task_family": record["task_family"],
        "supervision_type": record["supervision_type"],
        "source_text": record["source_text"],
        "model_input": record["model_input"],
        "target_text": record["target_text"],
        "text": record["model_input"],
        "linearized": record["target_text"],
        "loss_weight": float(record.get("loss_weight", 1.0)),
        "format_version": record["format_version"],
        "evidence_status": record.get("evidence_status"),
    }


def load_train_examples(
    path: str,
    training_mode: str = "gold_plus_evidence",
    fail_on_invalid: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if training_mode not in TRAINING_MODES:
        raise ValueError(f"training_mode must be one of {sorted(TRAINING_MODES)}")
    records = load_records(path)
    errors: List[str] = []
    counts = Counter()
    included = Counter()
    examples: List[Dict[str, Any]] = []
    for record in records:
        task_type = str(record.get("task_type") or "<missing>")
        counts[task_type] += 1
        record_errors = validate_train_record(record)
        if record_errors:
            errors.extend(record_errors)
            continue
        if include_record(record, training_mode):
            examples.append(trainer_example(record))
            included[task_type] += 1
    if errors and fail_on_invalid:
        raise ValueError("Invalid Stage-2 V2 train records:\n" + "\n".join(errors[:30]))
    return examples, {
        "source_format": FORMAT_VERSION,
        "training_mode": training_mode,
        "raw_records": len(records),
        "training_examples": len(examples),
        "task_counts": dict(sorted(counts.items())),
        "included_counts": dict(sorted(included.items())),
        "invalid_record_count": len(errors),
        "errors": errors[:100],
    }


def raw_prediction_records(
    path: str,
    schema_path: str,
    split_name: str,
    max_samples: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Create NER and oracle RE prediction records from raw gold in memory."""
    samples = load_records(path)
    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]
    schema = load_schema(schema_path)
    errors: List[str] = []
    examples: List[Dict[str, Any]] = []
    gold_entity_count = 0
    gold_relation_count = 0
    for index, sample in enumerate(samples):
        sample_errors = validate_raw_sample(sample, index)
        if sample_errors:
            errors.extend(sample_errors)
            continue
        source_id = source_id_for_sample(sample, index)
        candidates = build_candidates(sample)
        gold_entity_count += len(sample.get("entities", []))
        gold_relation_count += len(sample.get("relations", []))
        ner_record = {
            "id": f"{source_id}_ner_predict", "source_id": source_id, "raw_index": index,
            "task_type": "ner_predict", "task_family": "ner", "supervision_type": "predict",
            "source_text": sample["text"], "model_input": build_ner_prompt(sample["text"], schema),
            "target_text": json.dumps(ner_target(sample), ensure_ascii=False, separators=(",", ":")),
            "loss_weight": 1.0, "format_version": FORMAT_VERSION, "evidence_status": None,
        }
        re_record = {
            "id": f"{source_id}_re_predict_oracle", "source_id": source_id, "raw_index": index,
            "task_type": "re_predict_oracle", "task_family": "re", "supervision_type": "predict",
            "source_text": sample["text"], "model_input": build_re_prompt(sample["text"], candidates, schema),
            "target_text": json.dumps(re_target(sample, candidates), ensure_ascii=False, separators=(",", ":")),
            "loss_weight": 1.0, "format_version": FORMAT_VERSION, "evidence_status": None,
        }
        examples.extend([ner_record, re_record])
    if errors:
        raise ValueError(f"Invalid raw {split_name} data:\n" + "\n".join(errors[:30]))
    return examples, {
        "source_format": "raw_gold",
        "split_name": split_name,
        "raw_samples": len(samples),
        "prediction_examples": len(examples),
        "ner_predict_examples": len(samples),
        "re_predict_oracle_examples": len(samples),
        "gold_entities": gold_entity_count,
        "gold_relations": gold_relation_count,
        "note": "Oracle RE validation uses gold candidate entities; final evaluation must also report end-to-end RE.",
    }


def load_dataset_with_reports(
    train_path: str,
    schema_path: str,
    val_path: Optional[str] = None,
    test_path: Optional[str] = None,
    training_mode: str = "gold_plus_evidence",
) -> Tuple["DatasetDict", Dict[str, Dict[str, Any]]]:
    if Dataset is None or DatasetDict is None:
        raise ImportError("Install datasets: pip install datasets")
    datasets: Dict[str, Any] = {}
    reports: Dict[str, Dict[str, Any]] = {}
    train, reports["train"] = load_train_examples(train_path, training_mode=training_mode)
    datasets["train"] = Dataset.from_list(train)
    if val_path:
        val, reports["val"] = raw_prediction_records(val_path, schema_path, "val")
        datasets["val"] = Dataset.from_list(val)
    if test_path:
        test, reports["test"] = raw_prediction_records(test_path, schema_path, "test")
        datasets["test"] = Dataset.from_list(test)
    return DatasetDict(datasets), reports
