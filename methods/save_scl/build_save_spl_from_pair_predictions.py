#!/usr/bin/env python3
"""Build label preference data from real Pair-RE prediction errors.

This mines model-observed mistakes instead of heuristic negatives:

- false positive: gold NO_RELATION, predicted positive relation
  chosen={"label":"NO_RELATION"}, rejected={"label": predicted_label}
- positive confusion: gold positive relation, predicted different positive relation
  chosen={"label": gold_label}, rejected={"label": predicted_label}

The output intentionally keeps the existing SAVE-SCL training field names
(`positive_target`, `negative_target`) so the trainer can reuse the same
collator. With `--contrastive_loss_type preference`, positive means chosen and
negative means rejected.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

PAIR_RE_DIR = Path(__file__).resolve().parents[1] / "pair_re"
if str(PAIR_RE_DIR) not in sys.path:
    sys.path.insert(0, str(PAIR_RE_DIR))

from stage2_pair_re_protocol import NO_RELATION, build_re_pair_prompt, load_records, load_schema, save_jsonl


def compact_label(label: str) -> str:
    return json.dumps({"label": str(label)}, ensure_ascii=False, separators=(",", ":"))


def iter_pair_details(prediction_rows: Iterable[Dict[str, Any]]):
    for row in prediction_rows:
        source_text = str(row.get("source_text") or "")
        raw_index = row.get("raw_index")
        source_id = row.get("source_id")
        for detail in row.get("oracle_pair_predictions") or []:
            yield row, detail, source_text, raw_index, source_id


def error_kind(gold_label: str, predicted_label: str) -> str | None:
    if predicted_label in {"", "__INVALID__", NO_RELATION}:
        return None
    if gold_label == NO_RELATION and predicted_label != NO_RELATION:
        return "false_positive"
    if gold_label != NO_RELATION and predicted_label != NO_RELATION and predicted_label != gold_label:
        return "positive_confusion"
    return None


def stable_key(row: Dict[str, Any], detail: Dict[str, Any], kind: str) -> Tuple[Any, ...]:
    head = detail.get("head") or {}
    tail = detail.get("tail") or {}
    return (
        kind,
        row.get("raw_index"),
        head.get("id"), head.get("text"), head.get("label"), head.get("occurrence"),
        tail.get("id"), tail.get("text"), tail.get("label"), tail.get("occurrence"),
        detail.get("gold_label"),
        detail.get("predicted_label"),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build SAVE-SPL label preference data from Pair-RE predictions.")
    parser.add_argument("--prediction_path", required=True)
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--report_path", default=None)
    parser.add_argument("--max_false_positive", type=int, default=1600)
    parser.add_argument("--max_positive_confusion", type=int, default=800)
    parser.add_argument("--max_per_rejected_label", type=int, default=700)
    parser.add_argument("--false_positive_weight", type=float, default=1.0)
    parser.add_argument("--positive_confusion_weight", type=float, default=0.8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    schema = load_schema(args.schema_path)
    prediction_rows = load_records(args.prediction_path)

    candidates: List[Dict[str, Any]] = []
    seen = set()
    skipped = Counter()
    for row, detail, source_text, raw_index, source_id in iter_pair_details(prediction_rows):
        gold_label = str(detail.get("gold_label") or "")
        predicted_label = str(detail.get("predicted_label") or "")
        kind = error_kind(gold_label, predicted_label)
        if not kind:
            skipped["not_preference_error"] += 1
            continue
        if predicted_label not in schema["relation_types"]:
            skipped["predicted_label_not_relation"] += 1
            continue
        if gold_label != NO_RELATION and gold_label not in schema["relation_types"]:
            skipped["gold_label_not_relation"] += 1
            continue
        head = detail.get("head") or {}
        tail = detail.get("tail") or {}
        if not source_text or not head or not tail:
            skipped["missing_source_or_pair"] += 1
            continue
        key = stable_key(row, detail, kind)
        if key in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(key)
        chosen = NO_RELATION if kind == "false_positive" else gold_label
        rejected = predicted_label
        candidates.append({
            "kind": kind,
            "raw_index": raw_index,
            "source_id": source_id,
            "source_text": source_text,
            "head": head,
            "tail": tail,
            "chosen": chosen,
            "rejected": rejected,
            "model_input": build_re_pair_prompt(source_text, head, tail, schema),
            "raw_prediction": detail.get("raw_prediction"),
        })

    selected: List[Dict[str, Any]] = []
    per_kind = Counter()
    per_rejected = Counter()
    for item in candidates:
        kind = item["kind"]
        if kind == "false_positive" and per_kind[kind] >= args.max_false_positive:
            continue
        if kind == "positive_confusion" and per_kind[kind] >= args.max_positive_confusion:
            continue
        if per_rejected[item["rejected"]] >= args.max_per_rejected_label:
            continue
        per_kind[kind] += 1
        per_rejected[item["rejected"]] += 1
        selected.append(item)

    output: List[Dict[str, Any]] = []
    per_chosen = Counter()
    for index, item in enumerate(selected):
        kind = item["kind"]
        weight = args.false_positive_weight if kind == "false_positive" else args.positive_confusion_weight
        per_chosen[item["chosen"]] += 1
        output.append({
            "format_version": "save_scl_v1",
            "preference_format_version": "save_spl_v1",
            "source_stage2_record_id": f"{item['source_id']}_pref_{index:06d}",
            "source_id": item["source_id"],
            "raw_index": item["raw_index"],
            "task_type": "save_spl_label_preference",
            "task_family": "re",
            "supervision_type": "contrastive",
            "contrastive_type": "label_preference",
            "preference_kind": kind,
            "pair_label": item["chosen"],
            "wrong_relation_label": item["rejected"],
            "head_candidate": item["head"],
            "tail_candidate": item["tail"],
            "model_input": item["model_input"],
            "positive_target": compact_label(item["chosen"]),
            "negative_target": compact_label(item["rejected"]),
            "chosen_target": compact_label(item["chosen"]),
            "rejected_target": compact_label(item["rejected"]),
            "contrastive_weight": round(float(weight), 6),
            "weight_details": {
                "preference_kind": kind,
                "chosen_label": item["chosen"],
                "rejected_label": item["rejected"],
                "source": "model_oracle_pair_prediction_error",
            },
            "source_text": item["source_text"],
            "raw_prediction": item["raw_prediction"],
        })

    save_jsonl(output, args.output_path)
    report = {
        "prediction_path": args.prediction_path,
        "output_path": args.output_path,
        "candidate_errors": len(candidates),
        "output_preference_pairs": len(output),
        "per_kind": dict(sorted(per_kind.items())),
        "per_chosen_label": dict(sorted(per_chosen.items())),
        "per_rejected_label": dict(sorted(per_rejected.items())),
        "skipped": dict(sorted(skipped.items())),
        "max_false_positive": args.max_false_positive,
        "max_positive_confusion": args.max_positive_confusion,
        "max_per_rejected_label": args.max_per_rejected_label,
    }
    report_path = Path(args.report_path or f"{args.output_path}.report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
