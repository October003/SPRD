#!/usr/bin/env python3
"""Build Stage-2 schema-guided relation-set training data.

This keeps the existing multi-task Student format but replaces full-pair
relation prediction with one text-level positive relation-set target:

- ner_predict: text -> entity mentions
- re_set_predict: text + gold entity candidates -> all supported relations
- ner_evidence: text -> entity evidence blocks
- re_pair_evidence_oracle: one gold relation -> grounded evidence

The auxiliary evidence reader accepts the V3 Mimo/teacher output format
(``entity_evidence_v2`` and ``relation_evidence_v2``).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from build_stage2_pair_re_data import (
    base_record,
    converted_re_pair_evidence_target,
    convert_ner_evidence_target,
    parse_tags,
)
from stage2_pair_re_protocol import (
    FORMAT_VERSION,
    build_candidates,
    build_ner_evidence_prompt,
    build_ner_prompt,
    build_re_pair_evidence_prompt,
    build_re_set_prompt,
    load_records,
    load_schema,
    model_candidate,
    ner_target,
    relation_to_ids,
    save_jsonl,
    source_id_for_sample,
    validate_raw_sample,
)


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got {value!r}")


def relation_set_target(sample: Dict[str, Any], candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    relations = [relation_to_ids(relation, candidates) for relation in sample.get("relations", [])]
    relations.sort(key=lambda item: (item["head_id"], item["label"], item["tail_id"]))
    return {"relations": relations}


def ner_prediction_record(
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    target = json.dumps(ner_target(sample), ensure_ascii=False, separators=(",", ":"))
    record = base_record(
        sample=sample,
        raw_index=raw_index,
        task_type="ner_predict",
        family="ner",
        supervision="predict",
        model_input=build_ner_prompt(sample["text"], schema),
        target_text=target,
    )
    record.update({
        "id": f"{record['source_id']}_ner_predict",
        "gold_entities": sample.get("entities", []),
        "gold_relations": [],
    })
    return record


def re_set_prediction_record(
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    candidates = build_candidates(sample)
    target = relation_set_target(sample, candidates)
    record = base_record(
        sample=sample,
        raw_index=raw_index,
        task_type="re_set_predict",
        family="re",
        supervision="predict",
        model_input=build_re_set_prompt(sample["text"], candidates, schema),
        target_text=json.dumps(target, ensure_ascii=False, separators=(",", ":")),
    )
    record.update({
        "id": f"{record['source_id']}_re_set_predict",
        "entity_candidates": [model_candidate(candidate) for candidate in candidates],
        "gold_entities": sample.get("entities", []),
        "gold_relations": sample.get("relations", []),
        "set_relation_count": len(target["relations"]),
    })
    return record


def v3_ner_evidence_record(
    teacher_record: Dict[str, Any],
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    if teacher_record.get("evidence_status") != "accepted":
        return None
    target = convert_ner_evidence_target(str(teacher_record.get("output_text") or ""), sample)
    if not target:
        return None
    record = base_record(
        sample=sample,
        raw_index=raw_index,
        task_type="ner_evidence",
        family="ner",
        supervision="evidence",
        model_input=build_ner_evidence_prompt(sample["text"], schema),
        target_text=target,
    )
    record.update({
        "id": f"{record['source_id']}_ner_evidence_v3",
        "source_evidence_score": None,
        "source_evidence_version": teacher_record.get("format_version"),
        "teacher_model": teacher_record.get("teacher_model"),
        "gold_entities": sample.get("entities", []),
        "gold_relations": [],
    })
    return record


def v3_relation_evidence_target(output_text: str, relation_id: Dict[str, str]) -> Optional[str]:
    tags = parse_tags(output_text)
    required = ("EVIDENCE_PASSAGE", "TRIGGER", "RELATION_REASON")
    if any(name not in tags for name in required):
        return None
    bridge = tags.get("REFERENCE_BRIDGE") or tags.get("ARGUMENT_LINK") or "NONE"
    return "\n".join([
        f"[HEAD_ID] {relation_id['head_id']}",
        f"[RELATION] {relation_id['label']}",
        f"[TAIL_ID] {relation_id['tail_id']}",
        f"[EVIDENCE_PASSAGE] {tags['EVIDENCE_PASSAGE']}",
        f"[REFERENCE_BRIDGE] {bridge}",
        f"[TRIGGER] {tags['TRIGGER']}",
        f"[RELATION_REASON] {tags['RELATION_REASON']}",
    ])


def v3_re_evidence_record(
    teacher_record: Dict[str, Any],
    sample: Dict[str, Any],
    raw_index: int,
    schema: Dict[str, Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    if teacher_record.get("evidence_status") != "accepted":
        return None
    relations = teacher_record.get("gold_relations") or []
    if len(relations) != 1 or not isinstance(relations[0], dict):
        return None
    candidates = build_candidates(sample)
    by_id = {str(candidate["id"]): candidate for candidate in candidates}
    try:
        relation_id = relation_to_ids(relations[0], candidates)
    except ValueError:
        return None
    target = v3_relation_evidence_target(str(teacher_record.get("output_text") or ""), relation_id)
    if not target:
        # Keep compatibility with older relation evidence blocks if present.
        target = converted_re_pair_evidence_target(str(teacher_record.get("output_text") or ""), relation_id)
    if not target:
        return None
    head = by_id[relation_id["head_id"]]
    tail = by_id[relation_id["tail_id"]]
    record = base_record(
        sample=sample,
        raw_index=raw_index,
        task_type="re_pair_evidence_oracle",
        family="re",
        supervision="evidence",
        model_input=build_re_pair_evidence_prompt(sample["text"], head, tail, relation_id["label"], schema),
        target_text=target,
    )
    record.update({
        "id": f"{record['source_id']}_re_pair_evidence_v3_{int(teacher_record.get('relation_index') or 0):03d}",
        "pair_label": relation_id["label"],
        "is_positive_pair": True,
        "head_candidate": model_candidate(head),
        "tail_candidate": model_candidate(tail),
        "head_candidate_full": dict(head),
        "tail_candidate_full": dict(tail),
        "relation_to_justify": relation_id,
        "source_evidence_score": None,
        "source_evidence_version": teacher_record.get("format_version"),
        "teacher_model": teacher_record.get("teacher_model"),
        "gold_entities": sample.get("entities", []),
        "gold_relations": [relations[0]],
    })
    return record


def index_teacher_records(records: Sequence[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    by_index: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        try:
            by_index[int(record["raw_index"])].append(record)
        except (KeyError, TypeError, ValueError):
            continue
    return by_index


def build_dataset(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_samples = load_records(args.raw_train_path)
    schema = load_schema(args.schema_path)
    teacher_records = load_records(args.aux_evidence_path) if args.aux_evidence_path else []
    teacher_by_index = index_teacher_records(teacher_records)

    errors: List[str] = []
    for raw_index, sample in enumerate(raw_samples):
        errors.extend(validate_raw_sample(sample, raw_index))
    if errors:
        raise ValueError("Invalid raw training data:\n" + "\n".join(errors[:50]))

    rows: List[Dict[str, Any]] = []
    stats = Counter()
    evidence_skipped = Counter()
    relation_label_counts = Counter()

    for raw_index, sample in enumerate(raw_samples):
        rows.append(ner_prediction_record(sample, raw_index, schema))
        stats["ner_predict"] += 1

        rows.append(re_set_prediction_record(sample, raw_index, schema))
        stats["re_set_predict"] += 1
        for relation in sample.get("relations", []):
            relation_label_counts[str(relation.get("label"))] += 1

        if not args.include_evidence:
            continue
        seen_evidence_ids: Set[str] = set()
        for teacher_record in teacher_by_index.get(raw_index, []):
            if teacher_record.get("source_text") and teacher_record.get("source_text") != sample.get("text"):
                evidence_skipped["source_text_mismatch"] += 1
                continue
            task_type = teacher_record.get("task_type")
            converted: Optional[Dict[str, Any]] = None
            if task_type == "entity_evidence_v2" and args.evidence_mode in {"all", "entity_only"}:
                converted = v3_ner_evidence_record(teacher_record, sample, raw_index, schema)
                if converted:
                    stats["ner_evidence"] += 1
            elif task_type == "relation_evidence_v2" and args.evidence_mode in {"all", "relation_only"}:
                converted = v3_re_evidence_record(teacher_record, sample, raw_index, schema)
                if converted:
                    stats["re_pair_evidence_oracle"] += 1
            if converted:
                if converted["id"] in seen_evidence_ids:
                    evidence_skipped["duplicate_converted_id"] += 1
                    continue
                seen_evidence_ids.add(converted["id"])
                rows.append(converted)
            elif task_type in {"entity_evidence_v2", "relation_evidence_v2"}:
                evidence_skipped[f"{task_type}_not_converted"] += 1

    report = {
        "format_version": FORMAT_VERSION,
        "protocol_variant": "schema_set_re_v1",
        "raw_train_samples": len(raw_samples),
        "input_aux_evidence_records": len(teacher_records),
        "include_evidence": bool(args.include_evidence),
        "evidence_mode": args.evidence_mode,
        "output_records": len(rows),
        "task_counts": dict(sorted(stats.items())),
        "relation_positive_label_counts": dict(sorted(relation_label_counts.items())),
        "gold_relation_count": sum(len(sample.get("relations", [])) for sample in raw_samples),
        "evidence_skipped": dict(sorted(evidence_skipped.items())),
        "notes": [
            "RE prediction is text-level set generation: one sample outputs all positive relations.",
            "No NO_RELATION pair records are generated.",
            "Entity type signatures are not used as hard constraints; same-type relations are allowed.",
            "Auxiliary relation evidence remains one gold relation -> grounded evidence.",
        ],
    }
    return rows, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Stage-2 Set-RE training records.")
    parser.add_argument("--raw_train_path", required=True)
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--aux_evidence_path", default=None, help="Accepted V3 teacher output JSONL")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--report_path", default=None)
    parser.add_argument("--include_evidence", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument(
        "--evidence_mode",
        choices=("all", "entity_only", "relation_only", "none"),
        default="all",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.evidence_mode == "none":
        args.include_evidence = False
    rows, report = build_dataset(args)
    save_jsonl(rows, args.output_path)
    report_path = Path(args.report_path or f"{args.output_path}.report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
