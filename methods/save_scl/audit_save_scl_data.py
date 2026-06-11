#!/usr/bin/env python3
"""Audit SAVE-SCL contrastive evidence data."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

PAIR_RE_DIR = Path(__file__).resolve().parents[1] / "pair_re"
if str(PAIR_RE_DIR) not in sys.path:
    sys.path.insert(0, str(PAIR_RE_DIR))

from stage2_pair_re_protocol import load_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit SAVE-SCL data.")
    parser.add_argument("--save_scl_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--stage2_pair_train_path", default=None)
    parser.add_argument("--student_negative_path", default=None)
    parser.add_argument("--build_report_path", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = load_records(args.save_scl_path)
    positive_evidence_records = None
    raw_negative_rows = None
    build_report: Dict[str, Any] = {}
    if args.stage2_pair_train_path:
        train_rows = load_records(args.stage2_pair_train_path)
        positive_evidence_records = sum(
            1 for row in train_rows
            if row.get("task_type") == "re_pair_evidence_oracle"
            and row.get("evidence_status") == "accepted"
        )
    if args.student_negative_path:
        raw_negative_rows = len(load_records(args.student_negative_path))
    if args.build_report_path and Path(args.build_report_path).exists():
        build_report = json.loads(Path(args.build_report_path).read_text(encoding="utf-8"))
    counts = Counter()
    per_relation = Counter()
    weights: List[float] = []
    inferred = Counter()
    generator = Counter()

    missing = []
    for idx, row in enumerate(rows):
        counts["rows"] += 1
        for field in ("model_input", "positive_target", "negative_target", "contrastive_weight", "pair_label"):
            if field not in row or row.get(field) in (None, ""):
                missing.append({"index": idx, "missing": field, "source_stage2_record_id": row.get("source_stage2_record_id")})
        label = str(row.get("pair_label"))
        per_relation[label] += 1
        try:
            weights.append(float(row.get("contrastive_weight", 0.0)))
        except Exception:
            weights.append(0.0)
        inferred[str((row.get("weight_details") or {}).get("inferred_negative_relation"))] += 1
        generator[str(row.get("negative_generator_model_path"))] += 1

    weights_sorted = sorted(weights)
    def pct(p: float) -> float:
        if not weights_sorted:
            return 0.0
        index = int(round((len(weights_sorted) - 1) * p))
        return weights_sorted[index]

    report = {
        "rows": len(rows),
        "positive_evidence_records": positive_evidence_records,
        "student_negative_raw_rows": raw_negative_rows,
        "usable_rate_over_positive_records": (
            len(rows) / max(int(positive_evidence_records), 1)
            if positive_evidence_records is not None else None
        ),
        "missing_required_fields": len(missing),
        "missing_examples": missing[:50],
        "per_relation_type": dict(sorted(per_relation.items())),
        "inferred_negative_relation_counts": dict(sorted(inferred.items())),
        "negative_generator_counts": dict(sorted(generator.items())),
        "weight_summary": {
            "min": min(weights) if weights else 0.0,
            "p25": pct(0.25),
            "median": pct(0.50),
            "p75": pct(0.75),
            "max": max(weights) if weights else 0.0,
            "avg": sum(weights) / max(len(weights), 1),
        },
        "build_filter_reason_counts": build_report.get("filter_reason_counts", {}),
        "build_stats": build_report.get("stats", {}),
        "recommendation": (
            "If rows are too few, lower --min_contrastive_weight or generate negatives "
            "from a weaker/earlier Student checkpoint with higher temperature."
        ),
    }
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
