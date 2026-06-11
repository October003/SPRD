#!/usr/bin/env python3
"""Build relation-level SAVE-SCL hard negatives for NO_RELATION pairs.

The first SAVE-SCL version contrasted positive evidence against student
negative evidence for gold positive relation pairs. That does not directly
penalize the dominant error type: NO_RELATION -> positive relation.

This script builds offline relation-level contrastive examples:

    positive_target = {"label":"NO_RELATION"}
    negative_target = {"label":"<plausible wrong positive relation>"}

The examples use existing re_pair_predict_oracle NO_RELATION records from the
stage-2 training data, so no additional generation pass is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

PAIR_RE_DIR = Path(__file__).resolve().parents[1] / "pair_re"
if str(PAIR_RE_DIR) not in sys.path:
    sys.path.insert(0, str(PAIR_RE_DIR))

from stage2_pair_re_protocol import load_records, save_jsonl

RELATIONS = ("AFF", "CON", "HAS", "LOI", "OCI", "USE")


def stable_bucket(*parts: object) -> int:
    text = "||".join(str(part) for part in parts)
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def candidate_relations(head_label: str, tail_label: str) -> List[str]:
    """Return plausible false-positive relation labels for an entity-type pair."""
    h = str(head_label or "").upper()
    t = str(tail_label or "").upper()
    candidates: List[str] = []

    if h == "BM" or t == "BM":
        candidates.append("USE")
    if t in {"CHR", "MRK", "QTL"} or h in {"QTL", "GENE", "MRK"}:
        candidates.append("LOI")
    if t in {"TRT", "ABS", "BIS", "GST"} or h in {"GENE", "QTL", "MRK", "VAR", "CROP"}:
        candidates.append("AFF")
    if h in {"CROP", "VAR", "GENE", "QTL"} or t in {"TRT", "GENE", "QTL", "VAR"}:
        candidates.append("HAS")
    if t in {"ABS", "BIS", "GST"} or h in {"ABS", "BIS", "GST"}:
        candidates.append("OCI")
    if h in {"CROP", "VAR", "CROSS", "BM"} or t in {"CROP", "VAR", "CROSS", "BM"}:
        candidates.append("CON")

    deduped = []
    for label in candidates:
        if label not in deduped:
            deduped.append(label)
    return deduped or list(RELATIONS)


def choose_wrong_relation(row: Dict[str, Any], false_positive_prior: Sequence[str]) -> str:
    head = row.get("head_candidate") or {}
    tail = row.get("tail_candidate") or {}
    candidates = candidate_relations(head.get("label"), tail.get("label"))

    # Prefer labels that are frequent false positives in the current model, but
    # only when compatible with the entity-type pair.
    for label in false_positive_prior:
        if label in candidates:
            return label

    return candidates[stable_bucket(row.get("id"), head.get("label"), tail.get("label")) % len(candidates)]


def relation_weight(row: Dict[str, Any], wrong_label: str) -> float:
    """Weight likely hard false positives a little higher than generic ones."""
    head = row.get("head_candidate") or {}
    tail = row.get("tail_candidate") or {}
    candidates = candidate_relations(head.get("label"), tail.get("label"))
    if wrong_label in candidates[:2]:
        return 1.0
    return 0.75


def select_rows(rows: Iterable[Dict[str, Any]], max_rows: int, seed: int) -> List[Dict[str, Any]]:
    selected = [
        row for row in rows
        if row.get("task_type") == "re_pair_predict_oracle"
        and row.get("pair_label") == "NO_RELATION"
        and row.get("target_text")
        and row.get("model_input")
    ]
    selected.sort(key=lambda row: stable_bucket(seed, row.get("id"), row.get("source_id")))
    if max_rows > 0:
        selected = selected[:max_rows]
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build relation-level SAVE-SCL hard negatives.")
    parser.add_argument("--stage2_pair_train_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--report_path", default=None)
    parser.add_argument("--max_rows", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--false_positive_prior",
        default="AFF,LOI,CON,HAS,USE,OCI",
        help="Comma-separated labels preferred when compatible with the entity pair.",
    )
    parser.add_argument("--contrastive_weight", type=float, default=1.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    prior = [item.strip().upper() for item in args.false_positive_prior.split(",") if item.strip()]
    rows = select_rows(load_records(args.stage2_pair_train_path), max_rows=args.max_rows, seed=args.seed)

    output: List[Dict[str, Any]] = []
    per_wrong_label = Counter()
    per_entity_pair = Counter()
    for row in rows:
        wrong_label = choose_wrong_relation(row, prior)
        head = row.get("head_candidate") or {}
        tail = row.get("tail_candidate") or {}
        weight = float(args.contrastive_weight) * relation_weight(row, wrong_label)
        per_wrong_label[wrong_label] += 1
        per_entity_pair[f"{head.get('label')}->{tail.get('label')}"] += 1
        output.append({
            "format_version": "save_scl_v1",
            "source_stage2_record_id": row.get("id"),
            "source_id": row.get("source_id"),
            "raw_index": row.get("raw_index"),
            "task_type": "save_scl_contrastive_relation_hard_negative",
            "task_family": "re",
            "supervision_type": "contrastive",
            "contrastive_type": "relation_hard_negative",
            "pair_label": "NO_RELATION",
            "wrong_relation_label": wrong_label,
            "head_candidate": head,
            "tail_candidate": tail,
            "model_input": row.get("model_input"),
            "positive_target": json.dumps({"label": "NO_RELATION"}, ensure_ascii=False, separators=(",", ":")),
            "negative_target": json.dumps({"label": wrong_label}, ensure_ascii=False, separators=(",", ":")),
            "contrastive_weight": round(weight, 6),
            "weight_details": {
                "hard_negative_type": "no_relation_vs_plausible_positive_relation",
                "wrong_relation_label": wrong_label,
                "head_label": head.get("label"),
                "tail_label": tail.get("label"),
            },
            "source_text": row.get("source_text"),
        })

    save_jsonl(output, args.output_path)
    report = {
        "stage2_pair_train_path": args.stage2_pair_train_path,
        "output_path": args.output_path,
        "format_version": "save_scl_v1",
        "contrastive_type": "relation_hard_negative",
        "input_no_relation_rows_selected": len(rows),
        "output_contrastive_pairs": len(output),
        "max_rows": args.max_rows,
        "false_positive_prior": prior,
        "per_wrong_relation_label": dict(sorted(per_wrong_label.items())),
        "top_entity_label_pairs": dict(per_entity_pair.most_common(30)),
        "notes": [
            "Positive target is NO_RELATION; negative target is a plausible wrong positive relation.",
            "These pairs directly penalize NO_RELATION -> positive false positives.",
            "They are used only in margin contrastive loss, not as ordinary CE targets for the wrong relation.",
        ],
    }
    report_path = Path(args.report_path or f"{args.output_path}.report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
