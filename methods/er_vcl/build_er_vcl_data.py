#!/usr/bin/env python3
"""Build Entity-Relation Verified Contrastive Learning data from Pair-RE records."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


NO_RELATION = "NO_RELATION"
NO_ENTITY = "NO_ENTITY"


def load_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def schema_text(label: str, description: str, kind: str) -> str:
    if kind == "entity":
        return f"[ENTITY_SCHEMA]\n{label}: {description}"
    return f"[RELATION_SCHEMA]\n{label}: {description}"


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def marked_local_context(text: str, start: Optional[int], end: Optional[int], window: int) -> str:
    if start is None or end is None or start < 0 or end <= start or start >= len(text):
        return text
    left = max(0, start - window)
    right = min(len(text), end + window)
    return "".join([
        text[left:start],
        "[MENTION]",
        text[start:end],
        "[/MENTION]",
        text[end:right],
    ]).strip()


def entity_query(text: str, mention: Dict[str, Any], evidence: str = "", context_window: int = 160) -> str:
    context = marked_local_context(text, mention.get("start"), mention.get("end"), context_window)
    pieces = [
        "[TASK] encode marked entity mention for entity type contrast",
        "",
        "[LOCAL_CONTEXT]",
        context,
        "",
        "[MENTION_TEXT]",
        str(mention.get("text") or ""),
    ]
    if evidence:
        pieces.extend(["", "[VERIFIED_EVIDENCE]", evidence])
    pieces.extend(["", "[TEXT]", text])
    return "\n".join(pieces)


def relation_query(row: Dict[str, Any]) -> str:
    return "\n".join(
        [
            "[TASK] encode ordered entity pair for relation type contrast",
            "",
            "[HEAD]",
            json.dumps(row.get("head_candidate") or {}, ensure_ascii=False),
            "",
            "[TAIL]",
            json.dumps(row.get("tail_candidate") or {}, ensure_ascii=False),
            "",
            "[TEXT]",
            str(row.get("source_text") or ""),
        ]
    )


def iter_entity_rows(record: Dict[str, Any], context_window: int) -> Iterable[Dict[str, Any]]:
    if record.get("task_type") != "ner_predict":
        return
    text = str(record.get("source_text") or "")
    for index, entity in enumerate(record.get("gold_entities") or []):
        label = entity.get("label")
        mention_text = entity.get("text")
        if not label or not mention_text:
            continue
        mention = {
            "text": mention_text,
            "occurrence": entity.get("occurrence"),
            "start": entity.get("start"),
            "end": entity.get("end"),
        }
        yield {
            "format_version": "er_vcl_v1",
            "contrastive_kind": "entity",
            "source_id": record.get("source_id"),
            "source_stage2_record_id": record.get("id"),
            "label": label,
            "query_input": entity_query(text, mention, context_window=context_window),
            "weight": float(record.get("loss_weight", 1.0)),
            "mention": mention,
        }


def iter_relation_rows(record: Dict[str, Any], include_no_relation: bool) -> Iterable[Dict[str, Any]]:
    if record.get("task_type") != "re_pair_predict_oracle":
        return
    label = str(record.get("pair_label") or "")
    if not label:
        return
    if label == NO_RELATION and not include_no_relation:
        return
    if not record.get("head_candidate") or not record.get("tail_candidate"):
        return
    yield {
        "format_version": "er_vcl_v1",
        "contrastive_kind": "relation",
        "source_id": record.get("source_id"),
        "source_stage2_record_id": record.get("id"),
        "label": label,
        "query_input": relation_query(record),
        "weight": float(record.get("loss_weight", 1.0)),
        "head_candidate": record.get("head_candidate"),
        "tail_candidate": record.get("tail_candidate"),
        "is_positive_pair": bool(record.get("is_positive_pair", label != NO_RELATION)),
    }


def iter_mined_entity_error_rows(
    prediction_path: str,
    context_window: int,
    max_false_positive: int,
    max_type_confusion: int,
) -> Iterable[Dict[str, Any]]:
    predictions = json.loads(Path(prediction_path).read_text(encoding="utf-8"))
    fp_count = 0
    type_count = 0
    for sample in predictions:
        text = str(sample.get("source_text") or "")
        gold_entities = sample.get("gold_entities") or []
        pred_entities = sample.get("ner_resolved_entities") or []
        gold_full = {
            (int(ent.get("start")), int(ent.get("end")), str(ent.get("label")))
            for ent in gold_entities
            if ent.get("start") is not None and ent.get("end") is not None and ent.get("label")
        }
        gold_by_span: Dict[tuple[int, int], str] = {}
        for ent in gold_entities:
            if ent.get("start") is None or ent.get("end") is None or not ent.get("label"):
                continue
            gold_by_span[(int(ent["start"]), int(ent["end"]))] = str(ent["label"])

        for index, ent in enumerate(pred_entities):
            if ent.get("start") is None or ent.get("end") is None or not ent.get("label"):
                continue
            start = int(ent["start"])
            end = int(ent["end"])
            pred_label = str(ent["label"])
            text_value = str(ent.get("text") or text[start:end])
            if (start, end, pred_label) in gold_full:
                continue

            label = None
            error_kind = None
            weight = 1.0
            if (start, end) in gold_by_span and gold_by_span[(start, end)] != pred_label:
                if type_count >= max_type_confusion:
                    continue
                label = gold_by_span[(start, end)]
                error_kind = "entity_type_confusion"
                type_count += 1
                weight = 1.2
            else:
                if fp_count >= max_false_positive:
                    continue
                label = NO_ENTITY
                error_kind = "entity_false_positive"
                fp_count += 1
                weight = 1.0

            mention = {
                "text": text_value,
                "occurrence": ent.get("occurrence"),
                "start": start,
                "end": end,
                "predicted_label": pred_label,
            }
            yield {
                "format_version": "er_vcl_v1",
                "contrastive_kind": "entity",
                "source": "model_mined_entity_error",
                "entity_error_kind": error_kind,
                "source_id": sample.get("source_id"),
                "source_stage2_record_id": f"{sample.get('source_id')}_mined_entity_{index}",
                "label": label,
                "query_input": entity_query(text, mention, context_window=context_window),
                "weight": weight,
                "mention": mention,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ER-VCL contrastive data.")
    parser.add_argument("--stage2_train_path", required=True)
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--report_path", required=True)
    parser.add_argument("--include_entities", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--include_relations", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--include_no_relation", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--entity_context_window", type=int, default=160)
    parser.add_argument("--entity_prediction_path", default=None)
    parser.add_argument("--max_entity_false_positive", type=int, default=0)
    parser.add_argument("--max_entity_type_confusion", type=int, default=0)
    args = parser.parse_args()

    schema = json.loads(Path(args.schema_path).read_text(encoding="utf-8"))

    entity_schemas = {
        label: schema_text(label, desc, "entity")
        for label, desc in schema.get("entity_types", {}).items()
    }
    if args.entity_prediction_path and args.max_entity_false_positive > 0:
        entity_schemas[NO_ENTITY] = schema_text(
            NO_ENTITY,
            "not a valid entity mention from the target entity schema.",
            "entity",
        )
    relation_schemas = {
        label: schema_text(label, desc, "relation")
        for label, desc in schema.get("relation_types", {}).items()
    }
    relation_schemas[NO_RELATION] = schema_text(
        NO_RELATION,
        "no explicit target-schema relation is supported for this ordered mention pair.",
        "relation",
    )

    rows: List[Dict[str, Any]] = []
    for record in load_jsonl(args.stage2_train_path):
        if args.include_entities:
            rows.extend(iter_entity_rows(record, args.entity_context_window) or [])
        if args.include_relations:
            rows.extend(iter_relation_rows(record, args.include_no_relation) or [])
    if args.entity_prediction_path:
        rows.extend(iter_mined_entity_error_rows(
            prediction_path=args.entity_prediction_path,
            context_window=args.entity_context_window,
            max_false_positive=args.max_entity_false_positive,
            max_type_confusion=args.max_entity_type_confusion,
        ))

    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "format_version": "er_vcl_v1",
        "stage2_train_path": args.stage2_train_path,
        "output_path": args.output_path,
        "total_rows": len(rows),
        "include_entities": args.include_entities,
        "include_relations": args.include_relations,
        "include_no_relation": args.include_no_relation,
        "entity_context_window": args.entity_context_window,
        "entity_prediction_path": args.entity_prediction_path,
        "max_entity_false_positive": args.max_entity_false_positive,
        "max_entity_type_confusion": args.max_entity_type_confusion,
        "entity_schema_labels": list(entity_schemas),
        "relation_schema_labels": list(relation_schemas),
        "per_kind": Counter(row["contrastive_kind"] for row in rows),
        "per_source": Counter(row.get("source", "gold") for row in rows),
        "per_entity_error_kind": Counter(row.get("entity_error_kind", "gold") for row in rows if row["contrastive_kind"] == "entity"),
        "per_entity_label": Counter(row["label"] for row in rows if row["contrastive_kind"] == "entity"),
        "per_relation_label": Counter(row["label"] for row in rows if row["contrastive_kind"] == "relation"),
    }
    report["per_kind"] = dict(report["per_kind"])
    report["per_source"] = dict(report["per_source"])
    report["per_entity_error_kind"] = dict(report["per_entity_error_kind"])
    report["per_entity_label"] = dict(report["per_entity_label"])
    report["per_relation_label"] = dict(report["per_relation_label"])
    Path(args.report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
