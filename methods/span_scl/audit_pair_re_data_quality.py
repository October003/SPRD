#!/usr/bin/env python3
"""Sample Pair-RE entity/relation evidence for manual data-quality audit."""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


TAG_RE = re.compile(r"^\[([^\]]+)\]\s*(.*)$")


def load_records(path: Path) -> List[Dict[str, Any]]:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        return [row for row in parsed if isinstance(row, dict)]
    if isinstance(parsed, dict):
        for key in ("data", "records", "samples"):
            if isinstance(parsed.get(key), list):
                return [row for row in parsed[key] if isinstance(row, dict)]
        return [parsed]
    rows: List[Dict[str, Any]] = []
    for line in content.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def split_blocks(text: str, first_tag: str) -> List[str]:
    if not text or f"[{first_tag}]" not in text:
        return []
    marker = re.compile(rf"(?=^\[{re.escape(first_tag)}\]\s*)", re.MULTILINE)
    return [block.strip() for block in marker.split(text) if block.strip()]


def parse_tags(block: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    current: str | None = None
    for raw_line in block.splitlines():
        line = raw_line.strip()
        match = TAG_RE.match(line)
        if match:
            current = match.group(1)
            out[current] = match.group(2).strip()
        elif current and line:
            out[current] = f"{out[current]}\n{line}".strip()
    return out


def exact_in_text(value: str, text: str) -> bool:
    value = str(value or "").strip()
    if not value or value == "NONE":
        return True
    return value in text


def parse_json_target(row: Dict[str, Any]) -> Dict[str, Any]:
    try:
        value = json.loads(str(row.get("target_text") or "{}"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def pair_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    head = row.get("head_candidate_full") or row.get("head_candidate") or {}
    tail = row.get("tail_candidate_full") or row.get("tail_candidate") or {}
    return {
        "head": head,
        "tail": tail,
        "direction": f"{head.get('id', '?')}->{tail.get('id', '?')}",
        "type_signature": f"{head.get('label', '?')}->{tail.get('label', '?')}",
    }


def candidates_from_row(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    candidates = row.get("candidate_entities")
    if isinstance(candidates, list) and candidates:
        return candidates
    gold = row.get("gold_entities")
    if isinstance(gold, list):
        out = []
        for index, item in enumerate(sorted(
            [x for x in gold if isinstance(x, dict)],
            key=lambda x: (int(x.get("start", -1)), int(x.get("end", -1)), str(x.get("label", "")), str(x.get("text", ""))),
        )):
            out.append({
                "id": f"E{index}",
                "text": item.get("text"),
                "label": item.get("label"),
                "start": item.get("start"),
                "end": item.get("end"),
            })
        return out
    return []


def entity_items(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("task_type") != "ner_evidence":
            continue
        text = str(row.get("source_text") or "")
        for index, block in enumerate(split_blocks(str(row.get("target_text") or ""), "ENTITY")):
            tags = parse_tags(block)
            label = tags.get("TYPE", "<MISSING>")
            flags = []
            if not exact_in_text(tags.get("ENTITY", ""), text):
                flags.append("entity_not_in_text")
            if not exact_in_text(tags.get("EVIDENCE_SPAN", ""), text):
                flags.append("evidence_span_not_in_text")
            if not exact_in_text(tags.get("CONTEXT_TRIGGER", ""), text):
                flags.append("context_trigger_not_in_text")
            if not tags.get("BOUNDARY_REASON"):
                flags.append("missing_boundary_reason")
            items.append({
                "audit_type": "entity_evidence",
                "group": label,
                "id": f"{row.get('id')}#entity{index}",
                "source_id": row.get("source_id"),
                "source_text": text,
                "tags": tags,
                "auto_flags": flags,
                "manual_checklist": [
                    "mention boundary is exact",
                    "entity type is correct",
                    "evidence span supports the mention",
                    "context trigger is source-grounded",
                    "boundary reason is not hallucinated",
                ],
            })
    return items


def relation_evidence_items(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("task_type") != "re_pair_evidence_oracle":
            continue
        text = str(row.get("source_text") or "")
        tags = parse_tags(str(row.get("target_text") or ""))
        relation = tags.get("RELATION", "<MISSING>")
        flags = []
        for key in ("EVIDENCE_PASSAGE", "REFERENCE_BRIDGE", "TRIGGER"):
            if not exact_in_text(tags.get(key, ""), text):
                flags.append(f"{key.lower()}_not_in_text")
        if not tags.get("RELATION_REASON"):
            flags.append("missing_relation_reason")
        items.append({
            "audit_type": "relation_evidence",
            "group": relation,
            "id": row.get("id"),
            "source_id": row.get("source_id"),
            "source_text": text,
            "relation_to_justify": row.get("relation_to_justify"),
            "gold_relations": row.get("gold_relations", []),
            "candidate_entities": row.get("candidate_entities", []),
            "tags": tags,
            "auto_flags": flags,
            "manual_checklist": [
                "head/tail IDs match the intended mentions",
                "relation label is correct",
                "direction is correct",
                "evidence passage actually supports the relation",
                "trigger is informative rather than generic",
                "relation reason follows from source text",
            ],
        })
    return items


def pair_prediction_items(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("task_type") != "re_pair_predict_oracle":
            continue
        target = parse_json_target(row)
        label = str(target.get("label") or "<MISSING>")
        group = label if label != "NO_RELATION" else "NO_RELATION"
        items.append({
            "audit_type": "pair_prediction",
            "group": group,
            "id": row.get("id"),
            "source_id": row.get("source_id"),
            "source_text": row.get("source_text"),
            "candidate_pair": pair_from_row(row),
            "candidate_entities": candidates_from_row(row),
            "negative_sampling_reason": row.get("negative_sampling_reason"),
            "target": target,
            "gold_relations": row.get("gold_relations", []),
            "auto_flags": [],
            "manual_checklist": [
                "candidate pair is a valid evaluation candidate",
                "positive label is correct or NO_RELATION is truly negative",
                "type signature is plausible",
                "no unlabeled positive relation is hidden in negatives",
            ],
        })
    return items


def stratified_sample(items: Sequence[Dict[str, Any]], per_group: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[str(item.get("group", "<UNKNOWN>"))].append(item)
    sampled: List[Dict[str, Any]] = []
    for group in sorted(grouped):
        bucket = grouped[group]
        rng.shuffle(bucket)
        sampled.extend(bucket[:per_group])
    return sampled


def summarize(items: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    total = 0
    by_group: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    for item in items:
        total += 1
        by_group[str(item.get("group", "<UNKNOWN>"))] += 1
        for flag in item.get("auto_flags", []):
            flags[str(flag)] += 1
    return {"total": total, "by_group": dict(by_group), "auto_flags": dict(flags)}


def write_jsonl(items: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def compact_text(text: str, limit: int = 900) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def write_markdown(items: Sequence[Dict[str, Any]], path: Path, summary: Dict[str, Any]) -> None:
    lines = [
        "# Pair-RE Data Quality Audit Sample",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    for index, item in enumerate(items, 1):
        lines.extend([
            f"## {index}. {item['audit_type']} / {item.get('group')}",
            "",
            f"- id: `{item.get('id')}`",
            f"- source_id: `{item.get('source_id')}`",
            f"- auto_flags: `{', '.join(item.get('auto_flags', [])) or 'none'}`",
            f"- manual_status: TODO",
            f"- manual_issue: TODO",
            "",
            "Checklist:",
        ])
        lines.extend(f"- [ ] {entry}" for entry in item.get("manual_checklist", []))
        lines.extend([
            "",
            "Source text:",
            "",
            f"> {compact_text(str(item.get('source_text') or ''))}",
            "",
            "Structured content:",
            "",
            "```json",
            json.dumps({k: v for k, v in item.items() if k not in {"source_text", "manual_checklist"}}, ensure_ascii=False, indent=2),
            "```",
            "",
        ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="artifacts/processed_data/pair_re/train_stage2_pair_re_v1.jsonl")
    parser.add_argument("--output_dir", default="artifacts/data_quality/pair_re_audit_v1")
    parser.add_argument("--entity_per_type", type=int, default=8)
    parser.add_argument("--relation_per_label", type=int, default=8)
    parser.add_argument("--pair_per_label", type=int, default=8)
    parser.add_argument("--negative_pair_samples", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_records(Path(args.data_path))
    out_dir = Path(args.output_dir)

    entities = entity_items(rows)
    relation_evidence = relation_evidence_items(rows)
    pairs = pair_prediction_items(rows)
    positive_pairs = [item for item in pairs if item.get("group") != "NO_RELATION"]
    negative_pairs = [item for item in pairs if item.get("group") == "NO_RELATION"]

    sampled_entities = stratified_sample(entities, args.entity_per_type, args.seed)
    sampled_relation_evidence = stratified_sample(relation_evidence, args.relation_per_label, args.seed + 1)
    sampled_positive_pairs = stratified_sample(positive_pairs, args.pair_per_label, args.seed + 2)
    rng = random.Random(args.seed + 3)
    rng.shuffle(negative_pairs)
    sampled_negative_pairs = negative_pairs[: args.negative_pair_samples]
    sampled_all = sampled_entities + sampled_relation_evidence + sampled_positive_pairs + sampled_negative_pairs

    summary = {
        "data_path": args.data_path,
        "records": len(rows),
        "entity_evidence": summarize(entities),
        "relation_evidence": summarize(relation_evidence),
        "pair_prediction": summarize(pairs),
        "sampled": summarize(sampled_all),
        "design_note": {
            "EDKG": "schema/relation-level knowledge generated from relation definitions and train positives only; not instance gold evidence.",
            "Evidence": "instance-level source-grounded proof for a specific entity mention or relation pair.",
        },
    }

    write_jsonl(sampled_entities, out_dir / "entity_evidence_sample.jsonl")
    write_jsonl(sampled_relation_evidence, out_dir / "relation_evidence_sample.jsonl")
    write_jsonl(sampled_positive_pairs + sampled_negative_pairs, out_dir / "pair_prediction_sample.jsonl")
    write_jsonl(sampled_all, out_dir / "audit_sample_all.jsonl")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(sampled_all, out_dir / "audit_sample.md", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
