#!/usr/bin/env python3
"""Shared protocol utilities for Stage-2 Grounded-ID Pair/Set RE V1.

Protocol rules:
- NER predicts ``text``, ``label`` and 1-based exact-string ``occurrence``;
  offsets are restored deterministically in code.
- Pair-RE predicts one label for one ordered entity-mention pair.
- Set-RE predicts the complete positive relation set over provided candidates.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

FORMAT_VERSION = "stage2_pair_re_v1"
SOURCE_EVIDENCE_VERSION = "stage1_strict_v6"
NO_RELATION = "NO_RELATION"
PREDICT_TASKS = {"ner_predict", "re_pair_predict_oracle", "re_set_predict"}
EVIDENCE_TASKS = {"ner_evidence", "re_pair_evidence_oracle"}
TASK_TYPES = PREDICT_TASKS | EVIDENCE_TASKS
TRAINING_MODES = {"gold_only", "gold_plus_evidence", "evidence_only"}


def load_records(path: str) -> List[Dict[str, Any]]:
    """Load a JSON list/wrapper or JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(path)
    content = file_path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        if not all(isinstance(row, dict) for row in parsed):
            raise ValueError(f"{path}: JSON list must contain objects only")
        return parsed
    if isinstance(parsed, dict):
        for key in ("data", "records", "samples"):
            if isinstance(parsed.get(key), list):
                return list(parsed[key])
        return [parsed]
    rows: List[Dict[str, Any]] = []
    for line_number, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: JSONL row must be an object")
        rows.append(row)
    return rows


def save_jsonl(rows: Sequence[Dict[str, Any]], path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_schema(path: str) -> Dict[str, Dict[str, str]]:
    schema = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(schema.get("entity_types"), dict) or not isinstance(schema.get("relation_types"), dict):
        raise ValueError("Schema requires entity_types and relation_types objects")
    return schema


def schema_lines(entries: Dict[str, str]) -> str:
    return "\n".join(f"{label}: {description}" for label, description in entries.items())


def exact_spans(text: str, phrase: str) -> List[Tuple[int, int]]:
    if not phrase:
        return []
    return [(match.start(), match.end()) for match in re.finditer(re.escape(phrase), text)]


def occurrence_for_span(text: str, phrase: str, start: int, end: int) -> int:
    spans = exact_spans(text, phrase)
    for index, span in enumerate(spans, 1):
        if span == (start, end):
            return index
    raise ValueError(f"Mention {phrase!r} [{start}:{end}] is not an exact occurrence in text")


def validate_raw_sample(sample: Dict[str, Any], index: int) -> List[str]:
    sample_id = str(sample.get("id") or sample.get("source_id") or f"row_{index:06d}")
    errors: List[str] = []
    text = sample.get("text")
    if not isinstance(text, str) or not text:
        return [f"{sample_id}: empty text"]
    entities = sample.get("entities", [])
    relations = sample.get("relations", [])
    if not isinstance(entities, list):
        return [f"{sample_id}: entities must be a list"]
    if not isinstance(relations, list):
        return [f"{sample_id}: relations must be a list"]
    mention_keys: Set[Tuple[str, int, int, str]] = set()
    for entity_index, entity in enumerate(entities):
        prefix = f"{sample_id}.entities[{entity_index}]"
        if not isinstance(entity, dict):
            errors.append(f"{prefix}: not an object")
            continue
        try:
            start, end = int(entity["start"]), int(entity["end"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"{prefix}: start/end must be integers")
            continue
        phrase, label = entity.get("text"), entity.get("label")
        if not isinstance(phrase, str) or not isinstance(label, str):
            errors.append(f"{prefix}: text/label must be strings")
            continue
        if not (0 <= start < end <= len(text)) or text[start:end] != phrase:
            errors.append(f"{prefix}: offsets do not exactly match source text")
            continue
        mention_keys.add((phrase, start, end, label))
    for relation_index, relation in enumerate(relations):
        prefix = f"{sample_id}.relations[{relation_index}]"
        if not isinstance(relation, dict):
            errors.append(f"{prefix}: not an object")
            continue
        try:
            head = (str(relation["head"]), int(relation["head_start"]), int(relation["head_end"]), str(relation["head_type"]))
            tail = (str(relation["tail"]), int(relation["tail_start"]), int(relation["tail_end"]), str(relation["tail_type"]))
        except (KeyError, TypeError, ValueError):
            errors.append(f"{prefix}: incomplete endpoints")
            continue
        if head not in mention_keys:
            errors.append(f"{prefix}: head is not a gold entity mention")
        if tail not in mention_keys:
            errors.append(f"{prefix}: tail is not a gold entity mention")
        if not isinstance(relation.get("label"), str):
            errors.append(f"{prefix}: label must be a string")
    return errors


def source_id_for_sample(sample: Dict[str, Any], index: int) -> str:
    return str(sample.get("source_id") or sample.get("id") or f"row_{index:06d}")


def build_candidates(sample: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Create stable entity IDs from gold or resolved predicted mentions."""
    text = str(sample["text"])
    ordered = sorted(
        list(sample.get("entities", [])),
        key=lambda item: (int(item["start"]), int(item["end"]), str(item["label"]), str(item["text"])),
    )
    candidates: List[Dict[str, Any]] = []
    seen: Set[Tuple[int, int, str, str]] = set()
    for entity in ordered:
        key = (int(entity["start"]), int(entity["end"]), str(entity["text"]), str(entity["label"]))
        if key in seen:
            continue
        seen.add(key)
        candidates.append({
            "id": f"E{len(candidates)}",
            "text": key[2],
            "label": key[3],
            "occurrence": occurrence_for_span(text, key[2], key[0], key[1]),
            "start": key[0],
            "end": key[1],
        })
    return candidates


def candidate_endpoint_key(candidate: Dict[str, Any]) -> Tuple[str, int, int, str]:
    return (str(candidate["text"]), int(candidate["start"]), int(candidate["end"]), str(candidate["label"]))


def candidate_id_map(candidates: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, int, int, str], str]:
    return {candidate_endpoint_key(candidate): str(candidate["id"]) for candidate in candidates}


def model_candidate(candidate: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(candidate["id"]),
        "text": str(candidate["text"]),
        "label": str(candidate["label"]),
        "occurrence": int(candidate["occurrence"]),
    }


def render_candidates(candidates: Sequence[Dict[str, Any]]) -> str:
    if not candidates:
        return "<NONE>"
    return "\n".join(json.dumps(model_candidate(candidate), ensure_ascii=False, separators=(",", ":")) for candidate in candidates)


def ner_target(sample: Dict[str, Any]) -> Dict[str, Any]:
    candidates = build_candidates(sample)
    return {"entities": [
        {"text": item["text"], "label": item["label"], "occurrence": item["occurrence"]}
        for item in candidates
    ]}


def relation_to_ids(relation: Dict[str, Any], candidates: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    mapping = candidate_id_map(candidates)
    head_key = (str(relation["head"]), int(relation["head_start"]), int(relation["head_end"]), str(relation["head_type"]))
    tail_key = (str(relation["tail"]), int(relation["tail_start"]), int(relation["tail_end"]), str(relation["tail_type"]))
    if head_key not in mapping or tail_key not in mapping:
        raise ValueError(f"Relation endpoint cannot be mapped to candidate IDs: {relation}")
    return {"head_id": mapping[head_key], "label": str(relation["label"]), "tail_id": mapping[tail_key]}


def re_target(sample: Dict[str, Any], candidates: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    candidates = list(candidates) if candidates is not None else build_candidates(sample)
    return {"relations": [relation_to_ids(relation, candidates) for relation in sample.get("relations", [])]}


def build_ner_prompt(text: str, schema: Dict[str, Dict[str, str]]) -> str:
    return f"""[TASK] extract entity mentions

[ENTITY_LABELS]
{schema_lines(schema['entity_types'])}

[OUTPUT_FORMAT]
{{\"entities\":[{{\"text\":\"...\",\"label\":\"GENE\",\"occurrence\":1}}]}}
The occurrence is the 1-based exact-string occurrence in TEXT. Do not output character offsets.

[TEXT]
{text}"""


def build_re_prompt(text: str, candidates: Sequence[Dict[str, Any]], schema: Dict[str, Dict[str, str]]) -> str:
    return f"""[TASK] extract relations over candidate entity mentions

[RELATION_LABELS]
{schema_lines(schema['relation_types'])}

[ENTITY_CANDIDATES]
{render_candidates(candidates)}

[OUTPUT_FORMAT]
{{\"relations\":[{{\"head_id\":\"E0\",\"label\":\"CON\",\"tail_id\":\"E1\"}}]}}
Use only IDs listed in ENTITY_CANDIDATES. Output an empty relations list when no relation is supported.

[TEXT]
{text}"""


def build_re_set_prompt(text: str, candidates: Sequence[Dict[str, Any]], schema: Dict[str, Dict[str, str]]) -> str:
    return f"""[TASK] extract all explicitly supported relations

[RELATION_LABELS]
{schema_lines(schema['relation_types'])}

[ENTITY_CANDIDATES]
{render_candidates(candidates)}

[OUTPUT_FORMAT]
{{"relations":[{{"head_id":"E0","label":"CON","tail_id":"E1"}}]}}

[RULES]
Use only IDs listed in ENTITY_CANDIDATES.
Use only labels listed in RELATION_LABELS.
Output only positive relations explicitly supported by TEXT.
Do not output NO_RELATION.
Do not invent entities or entity IDs.
Direction matters: HEAD -> TAIL.
Relations between entities with the same type are allowed when TEXT explicitly supports them.
Output {{"relations":[]}} when no listed candidate pair has an explicitly supported relation.

[TEXT]
{text}"""


def build_ner_evidence_prompt(text: str, schema: Dict[str, Dict[str, str]]) -> str:
    return f"""[TASK] generate grounded entity evidence

[ENTITY_LABELS]
{schema_lines(schema['entity_types'])}

[OUTPUT_FORMAT]
[ENTITY] <mention text>
[TYPE] <entity label>
[OCCURRENCE] <1-based exact-string occurrence>
[EVIDENCE_SPAN] <exact mention text>
[CONTEXT_TRIGGER] <exact local source phrase>
[BOUNDARY_REASON] <source-grounded reason>

[TEXT]
{text}"""


def build_re_evidence_prompt(
    text: str,
    candidates: Sequence[Dict[str, Any]],
    relation_id: Dict[str, str],
    schema: Dict[str, Dict[str, str]],
) -> str:
    return f"""[TASK] justify one candidate relation with grounded evidence

[RELATION_LABELS]
{schema_lines(schema['relation_types'])}

[ENTITY_CANDIDATES]
{render_candidates(candidates)}

[RELATION_TO_JUSTIFY]
{json.dumps(relation_id, ensure_ascii=False, separators=(',', ':'))}

[OUTPUT_FORMAT]
[HEAD_ID] <candidate id>
[RELATION] <relation label>
[TAIL_ID] <candidate id>
[EVIDENCE_PASSAGE] <contiguous source passage>
[REFERENCE_BRIDGE] <source phrase or NONE>
[TRIGGER] <source phrase>
[RELATION_REASON] <source-grounded reason>

[TEXT]
{text}"""


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    cleaned = str(text or "").replace("```json", "").replace("```", "").strip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def resolve_ner_payload(text: str, payload: Optional[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Restore offsets from predicted text/label/occurrence objects."""
    errors: List[str] = []
    if not isinstance(payload, dict) or not isinstance(payload.get("entities"), list):
        return [], ["entities must be a JSON list"]
    resolved: List[Dict[str, Any]] = []
    seen: Set[Tuple[int, int, str, str]] = set()
    for index, item in enumerate(payload["entities"]):
        if not isinstance(item, dict):
            errors.append(f"entities[{index}] is not an object")
            continue
        phrase, label = item.get("text"), item.get("label")
        try:
            occurrence = int(item.get("occurrence"))
        except (TypeError, ValueError):
            occurrence = -1
        if not isinstance(phrase, str) or not isinstance(label, str) or occurrence <= 0:
            errors.append(f"entities[{index}] requires text, label and positive occurrence")
            continue
        spans = exact_spans(text, phrase)
        if occurrence > len(spans):
            errors.append(f"entities[{index}] occurrence does not exist in TEXT")
            continue
        start, end = spans[occurrence - 1]
        key = (start, end, phrase, label)
        if key in seen:
            continue
        seen.add(key)
        resolved.append({"start": start, "end": end, "text": phrase, "label": label})
    resolved.sort(key=lambda row: (row["start"], row["end"], row["label"], row["text"]))
    return resolved, errors


def resolved_entities_to_candidates(text: str, entities: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return build_candidates({"text": text, "entities": list(entities), "relations": []})


def resolve_re_payload(payload: Optional[Dict[str, Any]], candidates: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    if not isinstance(payload, dict) or not isinstance(payload.get("relations"), list):
        return [], ["relations must be a JSON list"]
    by_id = {str(candidate["id"]): candidate for candidate in candidates}
    resolved: List[Dict[str, Any]] = []
    seen: Set[Tuple[Any, ...]] = set()
    for index, item in enumerate(payload["relations"]):
        if not isinstance(item, dict):
            errors.append(f"relations[{index}] is not an object")
            continue
        head_id, tail_id, label = str(item.get("head_id", "")), str(item.get("tail_id", "")), item.get("label")
        if head_id not in by_id or tail_id not in by_id or not isinstance(label, str):
            errors.append(f"relations[{index}] uses invalid candidate ID or label")
            continue
        head, tail = by_id[head_id], by_id[tail_id]
        relation = {
            "head": head["text"], "head_start": head["start"], "head_end": head["end"], "head_type": head["label"],
            "label": label,
            "tail": tail["text"], "tail_start": tail["start"], "tail_end": tail["end"], "tail_type": tail["label"],
        }
        key = relation_key(relation)
        if key not in seen:
            seen.add(key)
            resolved.append(relation)
    return resolved, errors


def entity_key(entity: Dict[str, Any]) -> Tuple[Any, ...]:
    return (int(entity["start"]), int(entity["end"]), str(entity["text"]), str(entity["label"]))


def relation_key(relation: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(relation["head"]), int(relation["head_start"]), int(relation["head_end"]), str(relation["head_type"]),
        str(relation["label"]), str(relation["tail"]), int(relation["tail_start"]), int(relation["tail_end"]), str(relation["tail_type"]),
    )


def prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6)}


# =============================================================================
# Full-Pair RE protocol
# =============================================================================

def allowed_pair_labels(schema: Dict[str, Dict[str, str]]) -> Set[str]:
    """All supervised pair labels, including the negative class."""
    return set(str(label) for label in schema["relation_types"]) | {NO_RELATION}


def enumerate_directed_pairs(
    candidates: Sequence[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Enumerate ALL ordered mention pairs except self-pairs.

    This is deliberately not type-pruned.  At validation/test time it keeps
    relation discovery in the model: the model must determine whether each
    ordered pair has a target relation or should be ``NO_RELATION``.
    """
    return [
        (head, tail)
        for head in candidates
        for tail in candidates
        if str(head["id"]) != str(tail["id"])
    ]


def gold_labels_by_pair(
    sample: Dict[str, Any],
    candidates: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[Tuple[str, str], Set[str]]:
    """Map ordered candidate IDs to their gold relation label set."""
    candidates = list(candidates) if candidates is not None else build_candidates(sample)
    labels: Dict[Tuple[str, str], Set[str]] = {}
    for relation in sample.get("relations", []):
        relation_ids = relation_to_ids(relation, candidates)
        pair_key = (str(relation_ids["head_id"]), str(relation_ids["tail_id"]))
        labels.setdefault(pair_key, set()).add(str(relation_ids["label"]))
    return labels


def single_pair_label(
    label_set: Set[str],
    source_id: str,
    head_id: str,
    tail_id: str,
) -> str:
    """Return a single-class target, failing loudly on multi-label relation pairs."""
    if not label_set:
        return NO_RELATION
    if len(label_set) > 1:
        raise ValueError(
            f"{source_id}: pair {head_id}->{tail_id} has multiple gold labels "
            f"{sorted(label_set)}. The current Pair-RE protocol is single-label; "
            "audit the annotation or upgrade the target to multi-label classification."
        )
    return next(iter(label_set))


def re_pair_target(label: str) -> Dict[str, str]:
    return {"label": str(label)}


def build_re_pair_prompt(
    text: str,
    head_candidate: Dict[str, Any],
    tail_candidate: Dict[str, Any],
    schema: Dict[str, Dict[str, str]],
) -> str:
    """Prompt for one ordered pair relation decision."""
    head_json = json.dumps(model_candidate(head_candidate), ensure_ascii=False, separators=(",", ":"))
    tail_json = json.dumps(model_candidate(tail_candidate), ensure_ascii=False, separators=(",", ":"))
    return f"""[TASK] classify the target relation for one ordered entity-mention pair

[RELATION_LABELS]
{schema_lines(schema['relation_types'])}
{NO_RELATION}: no relation from the target schema is explicitly supported for this ordered mention pair.

[HEAD]
{head_json}

[TAIL]
{tail_json}

[OUTPUT_FORMAT]
{{"label":"CON"}}
Return exactly one label from RELATION_LABELS. Direction matters: HEAD -> TAIL.
Use {NO_RELATION} when the text does not explicitly support a target relation for this pair.

[TEXT]
{text}"""


def build_re_pair_evidence_prompt(
    text: str,
    head_candidate: Dict[str, Any],
    tail_candidate: Dict[str, Any],
    relation_label: str,
    schema: Dict[str, Dict[str, str]],
) -> str:
    """Evidence auxiliary prompt for one positive pair only."""
    head_json = json.dumps(model_candidate(head_candidate), ensure_ascii=False, separators=(",", ":"))
    tail_json = json.dumps(model_candidate(tail_candidate), ensure_ascii=False, separators=(",", ":"))
    return f"""[TASK] justify one positive relation pair with grounded evidence

[RELATION_LABELS]
{schema_lines(schema['relation_types'])}

[HEAD]
{head_json}

[TAIL]
{tail_json}

[GOLD_RELATION_TO_JUSTIFY]
{relation_label}

[OUTPUT_FORMAT]
[HEAD_ID] <candidate id>
[RELATION] <relation label>
[TAIL_ID] <candidate id>
[EVIDENCE_PASSAGE] <contiguous source passage>
[REFERENCE_BRIDGE] <source phrase or NONE>
[TRIGGER] <source phrase>
[RELATION_REASON] <source-grounded reason>

[TEXT]
{text}"""


def relation_from_pair(
    head_candidate: Dict[str, Any],
    tail_candidate: Dict[str, Any],
    relation_label: str,
) -> Optional[Dict[str, Any]]:
    """Restore an offset-bearing relation from a non-negative pair prediction."""
    if relation_label == NO_RELATION:
        return None
    return {
        "head": str(head_candidate["text"]),
        "head_start": int(head_candidate["start"]),
        "head_end": int(head_candidate["end"]),
        "head_type": str(head_candidate["label"]),
        "label": str(relation_label),
        "tail": str(tail_candidate["text"]),
        "tail_start": int(tail_candidate["start"]),
        "tail_end": int(tail_candidate["end"]),
        "tail_type": str(tail_candidate["label"]),
    }


def resolve_re_pair_payload(
    payload: Optional[Dict[str, Any]],
    head_candidate: Dict[str, Any],
    tail_candidate: Dict[str, Any],
    schema: Dict[str, Dict[str, str]],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Resolve ``{"label": ...}`` into either one full relation or no relation."""
    if not isinstance(payload, dict) or not isinstance(payload.get("label"), str):
        return None, ["pair prediction must be a JSON object with string field 'label'"]
    label = str(payload["label"])
    allowed = allowed_pair_labels(schema)
    if label not in allowed:
        return None, [f"unsupported pair label: {label!r}"]
    return relation_from_pair(head_candidate, tail_candidate, label), []
