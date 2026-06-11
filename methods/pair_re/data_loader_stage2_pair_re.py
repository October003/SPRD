#!/usr/bin/env python3
"""Data loader for Stage-2 Grounded-ID Full-Pair RE V1.

What changed from ``data_loader_stage2_v2.py``
-----------------------------------------------
1. NER remains ``ner_predict`` with ``text + label + occurrence`` targets.
2. RE training records are now ``re_pair_predict_oracle``:
   one ordered entity-mention pair -> one relation label or ``NO_RELATION``.
3. RE evidence records are now ``re_pair_evidence_oracle``:
   grounded evidence for one positive relation pair only.
4. Raw validation/test are converted in memory to:
   - one NER record per source text;
   - ALL directed gold-entity mention pairs for Oracle Pair-RE evaluation.
   No type-based candidate pruning is applied in the main evaluation loader.

Important experimental rule
---------------------------
Training may contain sampled negative pairs produced by the data builder.
Validation/test enumerate all directed pairs so Oracle RE still evaluates
relation discovery rather than only classification on gold relation pairs.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from stage2_pair_re_protocol import (
    EVIDENCE_TASKS,
    FORMAT_VERSION,
    NO_RELATION,
    PREDICT_TASKS,
    TASK_TYPES,
    TRAINING_MODES,
    allowed_pair_labels,
    build_candidates,
    build_ner_prompt,
    build_re_pair_prompt,
    enumerate_directed_pairs,
    gold_labels_by_pair,
    load_records,
    load_schema,
    model_candidate,
    ner_target,
    re_pair_target,
    single_pair_label,
    source_id_for_sample,
    validate_raw_sample,
)

try:
    from datasets import Dataset, DatasetDict
except ImportError:
    Dataset = None
    DatasetDict = None


def validate_candidate(candidate: Any, location: str) -> List[str]:
    errors: List[str] = []
    if not isinstance(candidate, dict):
        return [f"{location}: candidate must be an object"]
    for field in ("id", "text", "label", "occurrence"):
        if field not in candidate:
            errors.append(f"{location}: missing candidate field {field!r}")
    return errors


def validate_train_record(
    record: Dict[str, Any],
    relation_labels: Optional[set[str]] = None,
) -> List[str]:
    """Validate one builder-produced Pair-RE training record.

    This loader intentionally rejects old ``re_predict_oracle`` set-generation
    records, ensuring that old and new RE protocols are not mixed accidentally.
    """
    errors: List[str] = []
    record_id = str(record.get("id") or "<missing-id>")
    task_type = str(record.get("task_type") or "")

    if record.get("format_version") != FORMAT_VERSION:
        errors.append(
            f"{record_id}: wrong format_version {record.get('format_version')!r}; "
            f"expected {FORMAT_VERSION!r}. Rebuild the Stage-2 Pair-RE training file."
        )
    if task_type not in TASK_TYPES:
        errors.append(
            f"{record_id}: unsupported task_type {task_type!r}; "
            "old re_predict_oracle/re_evidence_oracle records are not accepted."
        )
        return errors

    if not isinstance(record.get("source_text"), str) or not record["source_text"]:
        errors.append(f"{record_id}: empty source_text")
    if not isinstance(record.get("model_input"), str) or not record["model_input"]:
        errors.append(f"{record_id}: empty model_input")
    if not isinstance(record.get("target_text"), str) or not record["target_text"]:
        errors.append(f"{record_id}: empty target_text")

    if task_type in PREDICT_TASKS:
        try:
            parsed = json.loads(record.get("target_text") or "")
        except json.JSONDecodeError as exc:
            errors.append(f"{record_id}: invalid JSON prediction target: {exc}")
            return errors

        if task_type == "ner_predict":
            if not isinstance(parsed.get("entities"), list):
                errors.append(f"{record_id}: ner_predict requires an entities list target")
        elif task_type == "re_pair_predict_oracle":
            label = parsed.get("label")
            if not isinstance(label, str):
                errors.append(f"{record_id}: re_pair_predict_oracle requires {{'label': <str>}} target")
            elif relation_labels is not None and label not in relation_labels:
                errors.append(f"{record_id}: unsupported pair target label {label!r}")
            errors.extend(validate_candidate(record.get("head_candidate"), f"{record_id}.head_candidate"))
            errors.extend(validate_candidate(record.get("tail_candidate"), f"{record_id}.tail_candidate"))
            declared_positive = bool(record.get("is_positive_pair", label != NO_RELATION))
            if isinstance(label, str) and declared_positive != (label != NO_RELATION):
                errors.append(f"{record_id}: is_positive_pair conflicts with target label {label!r}")
        elif task_type == "re_set_predict":
            relations = parsed.get("relations")
            if not isinstance(relations, list):
                errors.append(f"{record_id}: re_set_predict requires a relations list target")
            else:
                seen = set()
                for index, relation in enumerate(relations):
                    if not isinstance(relation, dict):
                        errors.append(f"{record_id}: relations[{index}] must be an object")
                        continue
                    head_id = relation.get("head_id")
                    label = relation.get("label")
                    tail_id = relation.get("tail_id")
                    if not isinstance(head_id, str):
                        errors.append(f"{record_id}: relations[{index}] missing string field 'head_id'")
                    if not isinstance(label, str):
                        errors.append(f"{record_id}: relations[{index}] missing string field 'label'")
                    elif relation_labels is not None and label not in relation_labels:
                        errors.append(f"{record_id}: unsupported set target label {label!r}")
                    if not isinstance(tail_id, str):
                        errors.append(f"{record_id}: relations[{index}] missing string field 'tail_id'")
                    if isinstance(head_id, str) and isinstance(tail_id, str) and head_id == tail_id:
                        errors.append(f"{record_id}: relations[{index}] has identical head_id and tail_id")
                    key = (head_id, label, tail_id)
                    if key in seen:
                        errors.append(f"{record_id}: duplicate relation target {key}")
                    seen.add(key)
    else:
        if record.get("evidence_status") != "accepted":
            errors.append(f"{record_id}: evidence task must have evidence_status='accepted'")
        if float(record.get("loss_weight", 0.0)) <= 0:
            errors.append(f"{record_id}: evidence task must have positive loss_weight")
        if task_type == "re_pair_evidence_oracle":
            errors.extend(validate_candidate(record.get("head_candidate"), f"{record_id}.head_candidate"))
            errors.extend(validate_candidate(record.get("tail_candidate"), f"{record_id}.tail_candidate"))
            label = str(record.get("pair_label") or "")
            if not label or label == NO_RELATION:
                errors.append(f"{record_id}: relation evidence must justify a positive pair label")
            elif relation_labels is not None and label not in relation_labels:
                errors.append(f"{record_id}: unsupported pair evidence label {label!r}")

    return errors


def include_record(record: Dict[str, Any], training_mode: str) -> bool:
    if training_mode == "gold_only":
        return record["task_type"] in PREDICT_TASKS
    if training_mode == "evidence_only":
        return record["task_type"] in EVIDENCE_TASKS
    if training_mode == "gold_plus_evidence":
        return record["task_type"] in TASK_TYPES
    raise ValueError(f"Unsupported training_mode: {training_mode!r}")


def effective_loss_weight(
    record: Dict[str, Any],
    re_positive_loss_weight: float,
    re_negative_loss_weight: float,
) -> Tuple[float, float]:
    """Apply pair class balancing only to the RE prediction task.

    Evidence records are positive auxiliary supervision and are not multiplied
    by the negative-class factor here.
    """
    base_weight = float(record.get("loss_weight", 1.0))
    multiplier = 1.0
    if record["task_type"] == "re_pair_predict_oracle":
        multiplier = (
            re_positive_loss_weight
            if bool(record.get("is_positive_pair", False))
            else re_negative_loss_weight
        )
    return base_weight * multiplier, multiplier


def trainer_example(
    record: Dict[str, Any],
    re_positive_loss_weight: float,
    re_negative_loss_weight: float,
) -> Dict[str, Any]:
    weight, pair_multiplier = effective_loss_weight(
        record, re_positive_loss_weight, re_negative_loss_weight
    )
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
        "loss_weight": weight,
        "base_loss_weight": float(record.get("loss_weight", 1.0)),
        "pair_weight_multiplier": pair_multiplier,
        "pair_label": record.get("pair_label"),
        "is_positive_pair": record.get("is_positive_pair"),
        "head_candidate": record.get("head_candidate"),
        "tail_candidate": record.get("tail_candidate"),
        "format_version": record["format_version"],
        "evidence_status": record.get("evidence_status"),
    }


def load_train_examples(
    path: str,
    schema_path: str,
    training_mode: str = "gold_plus_evidence",
    re_positive_loss_weight: float = 1.0,
    re_negative_loss_weight: float = 0.5,
    fail_on_invalid: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load builder-produced Pair-RE records.

    The builder, not the loader, decides which negative training pairs are
    sampled. This prevents validation/test candidate enumeration logic from
    leaking into training-data design.
    """
    if training_mode not in TRAINING_MODES:
        raise ValueError(f"training_mode must be one of {sorted(TRAINING_MODES)}")
    if re_positive_loss_weight <= 0 or re_negative_loss_weight < 0:
        raise ValueError("RE pair loss weights must be positive/non-negative.")

    schema = load_schema(schema_path)
    allowed_labels = allowed_pair_labels(schema)
    records = load_records(path)
    errors: List[str] = []
    counts = Counter()
    included = Counter()
    pair_targets = Counter()
    examples: List[Dict[str, Any]] = []

    for record in records:
        task_type = str(record.get("task_type") or "<missing>")
        counts[task_type] += 1
        record_errors = validate_train_record(record, relation_labels=allowed_labels)
        if record_errors:
            errors.extend(record_errors)
            continue
        if task_type == "re_pair_predict_oracle":
            pair_targets[str(json.loads(record["target_text"])["label"])] += 1
        if include_record(record, training_mode):
            examples.append(
                trainer_example(record, re_positive_loss_weight, re_negative_loss_weight)
            )
            included[task_type] += 1

    if errors and fail_on_invalid:
        raise ValueError("Invalid Stage-2 Pair-RE train records:\n" + "\n".join(errors[:30]))

    pair_total = sum(pair_targets.values())
    positive_pair_total = pair_total - pair_targets.get(NO_RELATION, 0)
    return examples, {
        "source_format": FORMAT_VERSION,
        "training_mode": training_mode,
        "raw_records": len(records),
        "training_examples": len(examples),
        "task_counts": dict(sorted(counts.items())),
        "included_counts": dict(sorted(included.items())),
        "pair_target_counts": dict(sorted(pair_targets.items())),
        "pair_positive_examples": positive_pair_total,
        "pair_negative_examples": pair_targets.get(NO_RELATION, 0),
        "pair_positive_rate": round(positive_pair_total / max(pair_total, 1), 6),
        "re_positive_loss_weight": re_positive_loss_weight,
        "re_negative_loss_weight": re_negative_loss_weight,
        "invalid_record_count": len(errors),
        "errors": errors[:100],
    }


def raw_prediction_records(
    path: str,
    schema_path: str,
    split_name: str,
    max_samples: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Construct NER and FULL Oracle Pair-RE records from raw gold data.

    For every raw source text:
    - exactly one ``ner_predict`` example is created;
    - every ordered pair of distinct gold entity mentions becomes one
      ``re_pair_predict_oracle`` example.

    This function intentionally performs no type/schema candidate pruning.
    Therefore pair-level evaluation still tests whether the model can find the
    few real relations among many non-relations.
    """
    samples = load_records(path)
    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]
    schema = load_schema(schema_path)
    errors: List[str] = []
    examples: List[Dict[str, Any]] = []
    gold_entity_count = 0
    gold_relation_count = 0
    pair_counts = Counter()

    for index, sample in enumerate(samples):
        sample_errors = validate_raw_sample(sample, index)
        if sample_errors:
            errors.extend(sample_errors)
            continue

        source_id = source_id_for_sample(sample, index)
        candidates = build_candidates(sample)
        try:
            labels_by_pair = gold_labels_by_pair(sample, candidates)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        gold_entity_count += len(sample.get("entities", []))
        gold_relation_count += len(sample.get("relations", []))

        examples.append({
            "id": f"{source_id}_ner_predict",
            "source_id": source_id,
            "raw_index": index,
            "task_type": "ner_predict",
            "task_family": "ner",
            "supervision_type": "predict",
            "source_text": sample["text"],
            "model_input": build_ner_prompt(sample["text"], schema),
            "target_text": json.dumps(ner_target(sample), ensure_ascii=False, separators=(",", ":")),
            "loss_weight": 1.0,
            "format_version": FORMAT_VERSION,
            "evidence_status": None,
        })

        for head, tail in enumerate_directed_pairs(candidates):
            pair_key = (str(head["id"]), str(tail["id"]))
            try:
                label = single_pair_label(
                    labels_by_pair.get(pair_key, set()), source_id, pair_key[0], pair_key[1]
                )
            except ValueError as exc:
                errors.append(str(exc))
                continue

            pair_counts[label] += 1
            examples.append({
                "id": f"{source_id}_re_pair_{head['id']}_{tail['id']}",
                "source_id": source_id,
                "raw_index": index,
                "task_type": "re_pair_predict_oracle",
                "task_family": "re",
                "supervision_type": "predict",
                "source_text": sample["text"],
                "model_input": build_re_pair_prompt(sample["text"], head, tail, schema),
                "target_text": json.dumps(re_pair_target(label), ensure_ascii=False, separators=(",", ":")),
                "pair_label": label,
                "is_positive_pair": label != NO_RELATION,
                "head_candidate": model_candidate(head),
                "tail_candidate": model_candidate(tail),
                "head_candidate_full": dict(head),
                "tail_candidate_full": dict(tail),
                "loss_weight": 1.0,
                "format_version": FORMAT_VERSION,
                "evidence_status": None,
            })

    if errors:
        raise ValueError(f"Invalid raw {split_name} data for Full-Pair RE:\n" + "\n".join(errors[:30]))

    re_pair_total = sum(pair_counts.values())
    re_pair_positive = re_pair_total - pair_counts.get(NO_RELATION, 0)
    return examples, {
        "source_format": "raw_gold",
        "protocol": FORMAT_VERSION,
        "split_name": split_name,
        "raw_samples": len(samples),
        "prediction_examples": len(examples),
        "ner_predict_examples": len(samples),
        "re_pair_predict_oracle_examples": re_pair_total,
        "gold_entities": gold_entity_count,
        "gold_relations": gold_relation_count,
        "pair_target_counts": dict(sorted(pair_counts.items())),
        "pair_positive_examples": re_pair_positive,
        "pair_negative_examples": pair_counts.get(NO_RELATION, 0),
        "pair_positive_rate": round(re_pair_positive / max(re_pair_total, 1), 6),
        "candidate_pruning": "none; all directed non-self gold-entity mention pairs are evaluated",
        "note": (
            "Oracle Pair-RE receives gold entity mentions but not gold relation pairs. "
            "The model must classify every ordered entity pair as a target relation or NO_RELATION. "
            "Final evaluation must additionally report end-to-end RE using predicted entities."
        ),
    }


def load_dataset_with_reports(
    train_path: str,
    schema_path: str,
    val_path: Optional[str] = None,
    test_path: Optional[str] = None,
    training_mode: str = "gold_plus_evidence",
    re_positive_loss_weight: float = 1.0,
    re_negative_loss_weight: float = 0.5,
) -> Tuple["DatasetDict", Dict[str, Dict[str, Any]]]:
    if Dataset is None or DatasetDict is None:
        raise ImportError("Install datasets: pip install datasets")

    datasets: Dict[str, Any] = {}
    reports: Dict[str, Dict[str, Any]] = {}

    train, reports["train"] = load_train_examples(
        train_path,
        schema_path=schema_path,
        training_mode=training_mode,
        re_positive_loss_weight=re_positive_loss_weight,
        re_negative_loss_weight=re_negative_loss_weight,
    )
    datasets["train"] = Dataset.from_list(train)

    if val_path:
        val, reports["val"] = raw_prediction_records(val_path, schema_path, "val")
        datasets["val"] = Dataset.from_list(val)
    if test_path:
        test, reports["test"] = raw_prediction_records(test_path, schema_path, "test")
        datasets["test"] = Dataset.from_list(test)

    return DatasetDict(datasets), reports
