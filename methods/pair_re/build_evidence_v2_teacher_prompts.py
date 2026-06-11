#!/usr/bin/env python3
"""Build teacher prompts for EDKG-guided entity and relation evidence V2."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence


def load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_jsonl(rows: Sequence[Dict[str, Any]], path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def schema_lines(schema: Dict[str, Any], key: str) -> str:
    values = schema[key]
    lines = []
    for label, value in values.items():
        if isinstance(value, dict):
            definition = value.get("definition", "")
            notes = "; ".join(str(x) for x in value.get("boundary_notes", []) or value.get("boundary_rules", []))
            lines.append(f"- {label}: {definition}" + (f" Notes: {notes}" if notes else ""))
        else:
            lines.append(f"- {label}: {value}")
    return "\n".join(lines)


def relation_edkg_block(edkg: Dict[str, Any], label: str) -> str:
    info = edkg["relation_types"][label]
    return "\n".join([
        f"[RELATION] {label}",
        f"[DEFINITION] {info.get('definition', '')}",
        f"[DIRECTION] {info.get('direction', '')}",
        "[POSITIVE_TYPE_SIGNATURES] " + ", ".join(info.get("positive_type_signatures", [])),
        "[POSITIVE_TRIGGERS] " + ", ".join(info.get("positive_triggers", [])),
        "[NEGATIVE_CONTRASTS] " + " | ".join(info.get("negative_contrasts", [])),
    ])


def global_rules_block(edkg: Dict[str, Any]) -> str:
    parts = []
    for title, key in [
        ("GLOBAL_ENTITY_RULES", "global_entity_rules"),
        ("GLOBAL_RELATION_RULES", "global_relation_rules"),
        ("FORBIDDEN_RELATION_PATTERNS", "forbidden_relation_patterns"),
    ]:
        values = edkg.get(key) or []
        if values:
            parts.append(f"[{title}]\n" + "\n".join(f"- {value}" for value in values))
    return "\n\n".join(parts)


def source_id(sample: Dict[str, Any], index: int) -> str:
    return str(sample.get("source_id") or sample.get("id") or f"row_{index:06d}")


def entity_exact(entity: Dict[str, Any], text: str) -> bool:
    try:
        start, end = int(entity["start"]), int(entity["end"])
    except (KeyError, TypeError, ValueError):
        return False
    return 0 <= start < end <= len(text) and text[start:end] == entity.get("text")


def relation_exact(relation: Dict[str, Any], text: str, entities: Sequence[Dict[str, Any]]) -> bool:
    entity_keys = {
        (str(e.get("text")), int(e.get("start")), int(e.get("end")), str(e.get("label")))
        for e in entities
        if entity_exact(e, text)
    }
    try:
        head = (str(relation["head"]), int(relation["head_start"]), int(relation["head_end"]), str(relation["head_type"]))
        tail = (str(relation["tail"]), int(relation["tail_start"]), int(relation["tail_end"]), str(relation["tail_type"]))
    except (KeyError, TypeError, ValueError):
        return False
    return (
        head in entity_keys
        and tail in entity_keys
        and text[head[1]:head[2]] == head[0]
        and text[tail[1]:tail[2]] == tail[0]
    )


def linearize_entities(entities: Sequence[Dict[str, Any]]) -> str:
    return "\n".join(
        json.dumps({
            "text": e["text"],
            "label": e["label"],
            "start": int(e["start"]),
            "end": int(e["end"]),
        }, ensure_ascii=False, separators=(",", ":"))
        for e in entities
    )


def linearize_relation(relation: Dict[str, Any]) -> str:
    return json.dumps({
        "head": relation["head"],
        "head_type": relation["head_type"],
        "head_start": int(relation["head_start"]),
        "head_end": int(relation["head_end"]),
        "label": relation["label"],
        "tail": relation["tail"],
        "tail_type": relation["tail_type"],
        "tail_start": int(relation["tail_start"]),
        "tail_end": int(relation["tail_end"]),
    }, ensure_ascii=False, separators=(",", ":"))


def build_entity_prompt(sample: Dict[str, Any], edkg: Dict[str, Any]) -> str:
    return f"""You are generating TKRE-style auxiliary supervision for agricultural entity extraction.

The GOLD entities are fixed. Do not add, delete, merge, split, relabel, or change offsets.
Your job is not annotation review. Your job is to produce source-grounded explanatory knowledge and a reusable structured template that help a student model learn entity boundary and entity type.

[ENTITY_TYPE_EDKG]
{schema_lines(edkg, "entity_types")}

{global_rules_block(edkg)}

[TEXT]
{sample["text"]}

[GOLD_ENTITIES]
{linearize_entities(sample.get("entities", []))}

[OUTPUT_FORMAT]
Return one block per gold entity, in the same order:
[ENTITY] <gold entity text>
[TYPE] <gold entity type>
[START] <gold start>
[END] <gold end>
[ENTITY_KNOWLEDGE] <one schema-level rule that explains why this mention belongs to TYPE>
[EVIDENCE_SPAN] <exact source substring equal to the entity text>
[CONTEXT_TRIGGER] <short exact local source phrase that supports the boundary/type>
[BOUNDARY_REASON] <one concise source-grounded reason>
[STRUCTURED_TEMPLATE] <TYPE>::<minimal complete mention pattern>::<local cue pattern>

[RULES]
- EVIDENCE_SPAN must exactly match TEXT[start:end].
- CONTEXT_TRIGGER must be copied from TEXT and should not be a weak word such as "in", "of", "and", "under", or "by".
- Do not introduce external biological facts.
- If the type is ambiguous under the schema, state the schema-based reason, not outside knowledge.
- ENTITY_KNOWLEDGE should be reusable knowledge about the entity type, not a new annotation decision.
- STRUCTURED_TEMPLATE should be a compact learning template derived from this instance.
"""


def build_relation_prompt(sample: Dict[str, Any], relation: Dict[str, Any], edkg: Dict[str, Any]) -> str:
    label = relation["label"]
    return f"""You are generating TKRE-style auxiliary supervision for agricultural relation extraction.

The GOLD relation is fixed. Do not add, delete, reverse, relabel, or change offsets.
Your job is not annotation review. Your job is to produce relation-level explanatory knowledge, instance-grounded evidence, and a reusable structured template that help a student model learn this relation.
Use the relation-level EDKG below to explain why this exact gold relation is supported and how it differs from confused neighboring relations.

[RELATION_EDKG]
{relation_edkg_block(edkg, label)}

[ALL_RELATION_LABELS]
{schema_lines(edkg, "relation_types")}

{global_rules_block(edkg)}

[TEXT]
{sample["text"]}

[GOLD_RELATION]
{linearize_relation(relation)}

[OUTPUT_FORMAT]
Return exactly one block:
[HEAD] <gold head text>
[HEAD_TYPE] <gold head type>
[HEAD_START] <gold head start>
[HEAD_END] <gold head end>
[RELATION] <gold relation label>
[TAIL] <gold tail text>
[TAIL_TYPE] <gold tail type>
[TAIL_START] <gold tail start>
[TAIL_END] <gold tail end>
[EDKG_RULE] <one copied or paraphrased relation-level rule from RELATION_EDKG>
[EVIDENCE_PASSAGE] <short exact contiguous source passage supporting this relation>
[TRIGGER] <short informative source phrase expressing the relation>
[ARGUMENT_LINK] <how the passage links HEAD to TAIL, using only source words>
[RELATION_REASON] <one concise reason grounded in EVIDENCE_PASSAGE and EDKG_RULE>
[POSITIVE_PATTERN] <HEAD_TYPE> --trigger/predicate pattern--> <TAIL_TYPE>
[STRUCTURED_TEMPLATE] <RELATION>::<HEAD_TYPE>-><TAIL_TYPE>::<trigger pattern>::<direction rule>
[CONFUSION_CHECK] <why the relation is not a likely confused label, or NONE>

[RULES]
- EVIDENCE_PASSAGE must be copied exactly from TEXT.
- EVIDENCE_PASSAGE must include the exact HEAD and TAIL strings when possible; if a bridge is necessary, ARGUMENT_LINK must name the exact bridge phrase.
- TRIGGER must be copied from EVIDENCE_PASSAGE and must not be only a weak connector such as "in", "of", "from", "by", "to", "for", "during", or "with".
- Direction matters. Explain HEAD -> TAIL according to RELATION_EDKG.
- Do not infer from co-occurrence alone.
- POSITIVE_PATTERN and STRUCTURED_TEMPLATE are auxiliary supervision signals; they must summarize the current gold instance under EDKG, not invent new labels.
- CONFUSION_CHECK should explicitly address common confusions such as HAS vs AFF, LOI vs AFF, USE direction, and CON vs HAS when relevant.
"""


def build_prompts(samples: Sequence[Dict[str, Any]], edkg: Dict[str, Any], task_mode: str) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    stats: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    for index, raw in enumerate(samples):
        text = raw.get("text")
        if not isinstance(text, str) or not text:
            skipped["empty_text"] += 1
            continue
        sid = source_id(raw, index)
        entities = [e for e in raw.get("entities", []) if isinstance(e, dict) and entity_exact(e, text)]
        if len(entities) != len(raw.get("entities", [])):
            skipped["bad_entity_offsets"] += 1
            continue
        sample = dict(raw)
        sample["source_id"] = sid
        sample["entities"] = entities
        if task_mode in {"both", "entity"} and entities:
            rows.append({
                "id": f"{sid}_entity_evidence_v2",
                "source_id": sid,
                "raw_index": index,
                "task_type": "entity_evidence_v2",
                "source_text": text,
                "gold_entities": entities,
                "gold_relations": [],
                "prompt": build_entity_prompt(sample, edkg),
                "format_version": "evidence_v2_teacher_prompt",
            })
            stats["entity_prompts"] += 1
        if task_mode in {"both", "relation"}:
            for relation_index, relation in enumerate(raw.get("relations", []) or []):
                if not isinstance(relation, dict) or not relation_exact(relation, text, entities):
                    skipped["bad_relation_offsets"] += 1
                    continue
                if relation.get("label") not in edkg.get("relation_types", {}):
                    skipped["unknown_relation_label"] += 1
                    continue
                rows.append({
                    "id": f"{sid}_relation_evidence_v2_{relation_index:03d}",
                    "source_id": sid,
                    "raw_index": index,
                    "relation_index": relation_index,
                    "task_type": "relation_evidence_v2",
                    "source_text": text,
                    "gold_entities": entities,
                    "gold_relations": [relation],
                    "relation_label": relation["label"],
                    "prompt": build_relation_prompt(sample, relation, edkg),
                    "format_version": "evidence_v2_teacher_prompt",
                })
                stats["relation_prompts"] += 1
                stats[f"relation_{relation['label']}"] += 1
    report = {
        "format_version": "evidence_v2_teacher_prompt",
        "raw_samples": len(samples),
        "prompt_records": len(rows),
        "task_counts": dict(sorted(stats.items())),
        "skipped": dict(sorted(skipped.items())),
        "notes": [
            "Entity evidence explains boundary/type and emits reusable ENTITY_KNOWLEDGE plus STRUCTURED_TEMPLATE.",
            "Relation evidence is EDKG-guided and emits EDKG_RULE, POSITIVE_PATTERN, STRUCTURED_TEMPLATE, and CONFUSION_CHECK.",
            "Teacher prompts are gold-conditioned; student prompts must not expose gold labels at inference.",
        ],
    }
    return rows, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_path", default="dataset/train.json")
    parser.add_argument("--edkg_path", default="methods/pair_re/schema_sprd_edkg_v1.json")
    parser.add_argument("--output_path", default="artifacts/processed_data/evidence_v2/train_evidence_v2_teacher_prompts.jsonl")
    parser.add_argument("--report_path", default=None)
    parser.add_argument("--task_mode", choices=("both", "entity", "relation"), default="both")
    args = parser.parse_args()

    samples = load_json(args.raw_path)
    if not isinstance(samples, list):
        raise ValueError("--raw_path must contain a JSON list")
    edkg = load_json(args.edkg_path)
    rows, report = build_prompts(samples, edkg, args.task_mode)
    save_jsonl(rows, args.output_path)
    report_path = Path(args.report_path or f"{args.output_path}.report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
