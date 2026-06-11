#!/usr/bin/env python3
"""Filter gold-conditioned teacher outputs before using them as auxiliary supervision."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


WEAK_EVIDENCE_TRIGGERS = {
    "in", "of", "from", "by", "to", "for", "during", "with", "under", "and", "at", "on", "via"
}
WEAK_HAS_PATTERNS = (
    "screened for",
    "evaluated for",
    "tested for",
    "studied for",
    "analyzed for",
    "analysis of",
)
MARKER_WORD_RE = re.compile(r"\b(snp|ssr|indel|dart|kasp|marker|markers|beadchip)\b", re.I)
METHOD_WORD_RE = re.compile(r"\b(gwas|mapping|analysis|seq|sequencing|wgcna|qtl mapping|association)\b", re.I)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: Sequence[Dict[str, Any]], path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower().strip(".,;:"))


def relation_risk_flags(row: Dict[str, Any], tags: Dict[str, str]) -> List[str]:
    relation = (row.get("gold_relations") or [{}])[0]
    label = str(relation.get("label") or row.get("relation_label") or "")
    head = str(relation.get("head") or "")
    tail = str(relation.get("tail") or "")
    head_type = str(relation.get("head_type") or "")
    tail_type = str(relation.get("tail_type") or "")
    trigger = norm(tags.get("TRIGGER"))
    passage = norm(tags.get("EVIDENCE_PASSAGE"))
    flags: List[str] = []

    if row.get("evidence_status") != "accepted":
        flags.append("teacher_output_not_accepted")
    if trigger in WEAK_EVIDENCE_TRIGGERS:
        flags.append("weak_trigger")
    if tags.get("HEAD") and tags.get("HEAD") != head:
        flags.append("teacher_changed_head")
    if tags.get("TAIL") and tags.get("TAIL") != tail:
        flags.append("teacher_changed_tail")
    if tags.get("RELATION") and tags.get("RELATION") != label:
        flags.append("teacher_changed_label")

    if label == "OCI" and not (head_type in {"TRT", "ABS", "BIS"} and tail_type == "GST"):
        flags.append("oci_direction_or_type_risk")
    if label == "HAS" and any(pattern in passage for pattern in WEAK_HAS_PATTERNS):
        flags.append("has_screening_context_risk")
    if label == "USE" and tail_type == "QTL" and MARKER_WORD_RE.search(tail):
        flags.append("tail_marker_mislabeled_as_qtl_risk")
    if label == "CON" and tail_type in {"QTL", "GENE", "MRK"} and head_type == "CROP":
        flags.append("con_crop_to_molecular_object_risk")
    if label == "AFF" and head_type == "BM" and not METHOD_WORD_RE.search(head):
        flags.append("aff_method_type_risk")
    if label == "LOI" and trigger in {"on", "in"}:
        flags.append("loi_location_trigger_too_weak")

    return flags


def entity_risk_flags(row: Dict[str, Any], tags: Dict[str, str]) -> List[str]:
    flags: List[str] = []
    if row.get("evidence_status") != "accepted":
        flags.append("teacher_output_not_accepted")
    if norm(tags.get("CONTEXT_TRIGGER")) in WEAK_EVIDENCE_TRIGGERS:
        flags.append("weak_context_trigger")
    return flags


def build_training_record(row: Dict[str, Any]) -> Dict[str, Any]:
    tags = dict((row.get("audit") or {}).get("parsed_tags") or {})
    task_type = str(row.get("task_type") or "")
    if task_type == "relation_evidence_v2":
        risk_flags = relation_risk_flags(row, tags)
        core = {
            "edkg_rule": tags.get("EDKG_RULE", ""),
            "evidence_passage": tags.get("EVIDENCE_PASSAGE", ""),
            "trigger": tags.get("TRIGGER", ""),
            "argument_link": tags.get("ARGUMENT_LINK", ""),
            "relation_reason": tags.get("RELATION_REASON", ""),
            "positive_pattern": tags.get("POSITIVE_PATTERN", ""),
            "structured_template": tags.get("STRUCTURED_TEMPLATE", ""),
            "confusion_check": tags.get("CONFUSION_CHECK", ""),
        }
    else:
        risk_flags = entity_risk_flags(row, tags)
        core = {
            "entity_knowledge": tags.get("ENTITY_KNOWLEDGE", ""),
            "evidence_span": tags.get("EVIDENCE_SPAN", ""),
            "context_trigger": tags.get("CONTEXT_TRIGGER", ""),
            "boundary_reason": tags.get("BOUNDARY_REASON", ""),
            "structured_template": tags.get("STRUCTURED_TEMPLATE", ""),
        }

    use_aux_loss = not risk_flags
    return {
        "id": row.get("id"),
        "source_id": row.get("source_id"),
        "task_type": task_type,
        "relation_label": row.get("relation_label"),
        "source_text": row.get("source_text"),
        "gold_entities": row.get("gold_entities", []),
        "gold_relations": row.get("gold_relations", []),
        "teacher_model": row.get("teacher_model"),
        "teacher_status": row.get("evidence_status"),
        "aux_quality": "usable" if use_aux_loss else "masked",
        "use_aux_loss": use_aux_loss,
        "risk_flags": risk_flags,
        "aux_supervision": core if use_aux_loss else {},
        "masked_aux_supervision": core if not use_aux_loss else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--report_path", default=None)
    args = parser.parse_args()

    rows = load_jsonl(args.input_path)
    out = [build_training_record(row) for row in rows]
    write_jsonl(out, args.output_path)

    report = {
        "input_path": args.input_path,
        "output_path": args.output_path,
        "records": len(out),
        "quality_counts": dict(Counter(row["aux_quality"] for row in out)),
        "task_quality_counts": {
            f"{task}:{quality}": count
            for (task, quality), count in sorted(Counter((row["task_type"], row["aux_quality"]) for row in out).items())
        },
        "risk_flag_counts": dict(Counter(flag for row in out for flag in row["risk_flags"])),
        "notes": [
            "Gold labels are preserved in every record.",
            "use_aux_loss=false means the gold-supervised sample can still be used, but teacher explanation/template fields should not be used as auxiliary targets.",
        ],
    }
    report_path = Path(args.report_path or f"{args.output_path}.report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
