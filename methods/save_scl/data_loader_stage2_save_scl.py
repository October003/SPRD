#!/usr/bin/env python3
"""Data loading helpers for Stage-2 Pair-RE + SAVE-SCL training."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PAIR_RE_DIR = Path(__file__).resolve().parents[1] / "pair_re"
if str(PAIR_RE_DIR) not in sys.path:
    sys.path.insert(0, str(PAIR_RE_DIR))

from data_loader_stage2_pair_re import load_train_examples
from stage2_pair_re_protocol import load_records


def load_save_scl_pairs(path: str, min_weight: float = 0.0) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = []
    invalid = []
    for row in load_records(path):
        if row.get("format_version") != "save_scl_v1":
            invalid.append(f"{row.get('source_stage2_record_id')}: wrong format_version")
            continue
        required = ("model_input", "positive_target", "negative_target", "contrastive_weight")
        if any(not row.get(field) for field in required):
            invalid.append(f"{row.get('source_stage2_record_id')}: missing required fields")
            continue
        weight = float(row.get("contrastive_weight", 0.0))
        if weight < min_weight:
            continue
        rows.append({
            "record_type": "save_scl",
            "source_stage2_record_id": row.get("source_stage2_record_id"),
            "source_id": row.get("source_id"),
            "raw_index": row.get("raw_index"),
            "pair_label": row.get("pair_label"),
            "model_input": row["model_input"],
            "positive_target": row["positive_target"],
            "negative_target": row["negative_target"],
            "contrastive_weight": weight,
            "weight_details": row.get("weight_details") or {},
        })
    report = {
        "save_scl_path": path,
        "loaded_contrastive_examples": len(rows),
        "invalid_count": len(invalid),
        "invalid_examples": invalid[:30],
        "min_weight": min_weight,
    }
    return rows, report


def load_sft_and_save_scl(
    train_path: str,
    save_scl_path: str,
    schema_path: str,
    training_mode: str = "gold_plus_evidence",
    re_positive_loss_weight: float = 1.0,
    re_negative_loss_weight: float = 0.5,
    min_contrastive_weight: float = 0.0,
):
    sft_examples, sft_report = load_train_examples(
        path=train_path,
        schema_path=schema_path,
        training_mode=training_mode,
        re_positive_loss_weight=re_positive_loss_weight,
        re_negative_loss_weight=re_negative_loss_weight,
    )
    save_scl_examples, scl_report = load_save_scl_pairs(save_scl_path, min_weight=min_contrastive_weight)
    return sft_examples, save_scl_examples, {"sft": sft_report, "save_scl": scl_report}
