#!/usr/bin/env python3
"""Build Stage-2 Grounded-ID V1 training data from raw gold + Stage-1 V6 evidence.

Key changes relative to the previous student protocol:
- NER prediction output is ``text + label + occurrence``; offsets are restored by code.
- RE prediction is oracle-candidate ID classification and is generated for EVERY raw
  training sample, including samples with an empty relation target.
- Student prompts contain the label schema.
- Accepted Stage-1 evidence is reused offline; no teacher API is called.
- Accepted per-relation evidence is recovered from a partially rejected V6 RE
  aggregate when ``relation_evidence_audit`` retains a valid selected candidate.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from stage2_v2_protocol import (
    FORMAT_VERSION,
    SOURCE_EVIDENCE_VERSION,
    build_candidates,
    build_ner_evidence_prompt,
    build_ner_prompt,
    build_re_evidence_prompt,
    build_re_prompt,
    load_records,
    load_schema,
    ner_target,
    re_target,
    relation_to_ids,
    save_jsonl,
    source_id_for_sample,
    validate_raw_sample,
    occurrence_for_span,
)

TAG_PATTERN = re.compile(r"^\[([^\]]+)\]\s*(.*)$")


def split_blocks(text: str, first_tag: str) -> List[str]:
    if not text or f"[{first_tag}]" not in text:
        return []
    marker = re.compile(rf"(?=^\[{re.escape(first_tag)}\]\s*)", re.MULTILINE)
    return [block.strip() for block in marker.split(text) if block.strip()]


def tags(block: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for line in block.splitlines():
        match = TAG_PATTERN.match(line.strip())
        if match:
            parsed[match.group(1)] = match.group(2).strip()
    return parsed


def prediction_record(
    sample: Dict[str, Any],
    raw_index: int,
    task_type: str,
    schema: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    source_id = source_id_for_sample(sample, raw_index)
    text = sample["text"]
    candidates = build_candidates(sample)
    if task_type == "ner_predict":
        prompt = build_ner_prompt(text, schema)
        target = ner_target(sample)
        family = "ner"
    elif task_type == "re_predict_oracle":
        prompt = build_re_prompt(text, candidates, schema)
        target = re_target(sample, candidates)
        family = "re"
    else:
        raise ValueError(task_type)
    return {
        "id": f"{source_id}_{task_type}",
        "source_id": source_id,
        "raw_index": raw_index,
        "source_text": text,
        "task_type": task_type,
        "task_family": family,
        "supervision_type": "predict",
        "model_input": prompt,
        "target_text": json.dumps(target, ensure_ascii=False, separators=(",", ":")),
        "loss_weight": 1.0,
        "evidence_status": None,
        "format_version": FORMAT_VERSION,
        "gold_entities": sample.get("entities", []),
        "gold_relations": sample.get("relations", []),
        "candidate_entities": candidates if family == "re" else [],
    }


def convert_ner_evidence_target(
    old_target: str,
    sample: Dict[str, Any],
) -> Optional[str]:
    candidate_lookup = {
        (str(entity["text"]), int(entity["start"]), int(entity["end"]), str(entity["label"])): entity
        for entity in sample.get("entities", [])
    }
    converted: List[str] = []
    for block in split_blocks(old_target, "ENTITY"):
        value = tags(block)
        try:
            key = (value["ENTITY"], int(value["START"]), int(value["END"]), value["TYPE"])
        except (KeyError, TypeError, ValueError):
            return None
        if key not in candidate_lookup:
            return None
        occurrence = occurrence_for_span(sample["text"], key[0], key[1], key[2])
        converted.append(
            "\n".join([
                f"[ENTITY] {key[0]}",
                f"[TYPE] {key[3]}",
                f"[OCCURRENCE] {occurrence}",
                f"[EVIDENCE_SPAN] {value.get('EVIDENCE_SPAN', key[0])}",
                f"[CONTEXT_TRIGGER] {value.get('CONTEXT_TRIGGER', '')}",
                f"[BOUNDARY_REASON] {value.get('BOUNDARY_REASON', '')}",
            ])
        )
    return "\n\n".join(converted) if converted else None


def ner_evidence_record(
    stage1_record: Dict[str, Any],
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    if stage1_record.get("evidence_status") != "accepted":
        return None
    target = convert_ner_evidence_target(str(stage1_record.get("evidence_target") or ""), sample)
    if not target:
        return None
    source_id = source_id_for_sample(sample, raw_index)
    return {
        "id": f"{source_id}_ner_evidence",
        "source_id": source_id,
        "raw_index": raw_index,
        "source_text": sample["text"],
        "task_type": "ner_evidence",
        "task_family": "ner",
        "supervision_type": "evidence",
        "model_input": build_ner_evidence_prompt(sample["text"], schema),
        "target_text": target,
        "loss_weight": 1.0,
        "evidence_status": "accepted",
        "source_evidence_score": stage1_record.get("evidence_score"),
        "source_evidence_version": stage1_record.get("format_version"),
        "format_version": FORMAT_VERSION,
        "gold_entities": sample.get("entities", []),
        "gold_relations": [],
        "candidate_entities": [],
    }


def converted_re_evidence_target(
    evidence_block: str,
    relation_id: Dict[str, str],
) -> Optional[str]:
    value = tags(evidence_block)
    required = ("EVIDENCE_PASSAGE", "REFERENCE_BRIDGE", "TRIGGER", "RELATION_REASON")
    if any(key not in value for key in required):
        return None
    return "\n".join([
        f"[HEAD_ID] {relation_id['head_id']}",
        f"[RELATION] {relation_id['label']}",
        f"[TAIL_ID] {relation_id['tail_id']}",
        f"[EVIDENCE_PASSAGE] {value['EVIDENCE_PASSAGE']}",
        f"[REFERENCE_BRIDGE] {value['REFERENCE_BRIDGE']}",
        f"[TRIGGER] {value['TRIGGER']}",
        f"[RELATION_REASON] {value['RELATION_REASON']}",
    ])


def selected_audit_block(audit: Dict[str, Any]) -> Optional[str]:
    if audit.get("evidence_status") != "accepted":
        return None
    candidates = audit.get("candidates") or []
    index = audit.get("selected_candidate_index")
    if isinstance(index, int) and 0 <= index < len(candidates):
        candidate = candidates[index]
        if candidate.get("accepted") and isinstance(candidate.get("text"), str):
            return candidate["text"]
    # A defensively tolerant fallback if an audit has one accepted candidate but no stored index.
    accepted = [candidate.get("text") for candidate in candidates if candidate.get("accepted") and isinstance(candidate.get("text"), str)]
    return accepted[0] if len(accepted) == 1 else None


def re_evidence_records(
    stage1_record: Dict[str, Any],
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> List[Dict[str, Any]]:
    """Recover accepted relation-wise evidence, including partial V6 aggregates."""
    source_id = source_id_for_sample(sample, raw_index)
    candidates = build_candidates(sample)
    recovered: List[Tuple[int, Dict[str, Any], str, float]] = []
    audits = stage1_record.get("relation_evidence_audit") or []
    if audits:
        for audit in audits:
            block = selected_audit_block(audit)
            relation = audit.get("relation")
            if block and isinstance(relation, dict):
                recovered.append((int(audit.get("relation_index", len(recovered))), relation, block, float(audit.get("evidence_score") or 0.0)))
    elif stage1_record.get("evidence_status") == "accepted":
        blocks = split_blocks(str(stage1_record.get("evidence_target") or ""), "HEAD")
        for relation_index, (relation, block) in enumerate(zip(sample.get("relations", []), blocks)):
            recovered.append((relation_index, relation, block, float(stage1_record.get("evidence_score") or 0.0)))

    records: List[Dict[str, Any]] = []
    seen = set()
    for relation_index, relation, old_block, score in recovered:
        try:
            relation_id = relation_to_ids(relation, candidates)
        except ValueError:
            continue
        key = (relation_id["head_id"], relation_id["label"], relation_id["tail_id"], relation_index)
        if key in seen:
            continue
        target = converted_re_evidence_target(old_block, relation_id)
        if not target:
            continue
        seen.add(key)
        records.append({
            "id": f"{source_id}_re_evidence_oracle_{relation_index:03d}",
            "source_id": source_id,
            "raw_index": raw_index,
            "source_text": sample["text"],
            "task_type": "re_evidence_oracle",
            "task_family": "re",
            "supervision_type": "evidence",
            "model_input": build_re_evidence_prompt(sample["text"], candidates, relation_id, schema),
            "target_text": target,
            "loss_weight": 1.0,
            "evidence_status": "accepted",
            "source_evidence_score": score,
            "source_evidence_version": stage1_record.get("format_version"),
            "format_version": FORMAT_VERSION,
            "gold_entities": sample.get("entities", []),
            "gold_relations": [relation],
            "candidate_entities": candidates,
            "relation_to_justify": relation_id,
        })
    return records


def build_dataset(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_samples = load_records(args.raw_train_path)
    schema = load_schema(args.schema_path)
    stage1_records = load_records(args.stage1_v6_path) if args.stage1_v6_path else []

    errors: List[str] = []
    for index, sample in enumerate(raw_samples):
        errors.extend(validate_raw_sample(sample, index))
    if errors:
        raise ValueError("Invalid raw train data:\n" + "\n".join(errors[:30]))

    stage1_by_index: Dict[int, List[Dict[str, Any]]] = {}
    for record in stage1_records:
        try:
            raw_index = int(record["raw_index"])
        except (KeyError, TypeError, ValueError):
            continue
        stage1_by_index.setdefault(raw_index, []).append(record)

    output: List[Dict[str, Any]] = []
    stats = Counter()
    recovered_from_partial = 0
    for raw_index, sample in enumerate(raw_samples):
        output.append(prediction_record(sample, raw_index, "ner_predict", schema))
        output.append(prediction_record(sample, raw_index, "re_predict_oracle", schema))
        stats["ner_predict"] += 1
        stats["re_predict_oracle"] += 1
        if not args.include_evidence:
            continue
        for stage1_record in stage1_by_index.get(raw_index, []):
            if stage1_record.get("text") and stage1_record.get("text") != sample.get("text"):
                continue
            if stage1_record.get("task_type") == "ner_evidence":
                converted = ner_evidence_record(stage1_record, sample, raw_index, schema)
                if converted:
                    output.append(converted)
                    stats["ner_evidence"] += 1
            elif stage1_record.get("task_type") == "re_evidence":
                converted_list = re_evidence_records(stage1_record, sample, raw_index, schema)
                if converted_list and stage1_record.get("evidence_status") != "accepted":
                    recovered_from_partial += len(converted_list)
                output.extend(converted_list)
                stats["re_evidence_oracle"] += len(converted_list)

    report = {
        "format_version": FORMAT_VERSION,
        "source_evidence_version": SOURCE_EVIDENCE_VERSION,
        "raw_train_samples": len(raw_samples),
        "input_stage1_records": len(stage1_records),
        "include_evidence": args.include_evidence,
        "output_records": len(output),
        "task_counts": dict(sorted(stats.items())),
        "relation_evidence_recovered_from_partially_rejected_v6_records": recovered_from_partial,
        "negative_re_prediction_samples": sum(not sample.get("relations") for sample in raw_samples),
        "notes": [
            "NER prediction targets do not contain character offsets; offsets are restored from occurrence at evaluation time.",
            "RE oracle prediction is emitted for every training text, including empty relations targets.",
            "RE evidence is relation-conditioned so valid blocks are not discarded when sibling relations fail evidence selection.",
        ],
    }
    return output, report


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Stage-2 Grounded-ID V1 multi-task train records.")
    parser.add_argument("--raw_train_path", required=True, help="Raw train JSON/JSONL with text/entities/relations")
    parser.add_argument("--stage1_v6_path", default=None, help="Existing Stage-1 strict V6 augmented output; optional for gold_only")
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--report_path", default=None)
    parser.add_argument("--include_evidence", type=str2bool, nargs="?", const=True, default=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows, report = build_dataset(args)
    save_jsonl(rows, args.output_path)
    report_path = Path(args.report_path or f"{args.output_path}.report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
