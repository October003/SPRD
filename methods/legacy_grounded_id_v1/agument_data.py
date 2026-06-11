#!/usr/bin/env python3
"""Stage-1 SPRD augmentation (STRICT V6): Gold + K-sampled Evidence.

Purpose
-------
Build the first-stage supervision set for low-resource agricultural IE:

    single teacher + gold-conditioned K-sampled structured evidence

The script deliberately excludes verify examples, hard/student negatives,
multi-teacher purification, and contrastive training.  Those belong to later
stages.

Student-facing task protocol
----------------------------
For each source text, records are emitted only when their annotations exist:

    ner_predict   : text -> gold entities JSON
    ner_evidence  : text -> best structured evidence for all gold entities
    re_predict    : text -> gold relations JSON
    re_evidence   : text -> merged best evidence for all gold relations

Important: relation evidence is generated and quality-filtered one gold
relation at a time internally, then merged into a single student target.
This retains per-relation filtering without producing identical student inputs
with conflicting single-relation targets.

Core safety rules
-----------------
1. The teacher sees gold labels only to explain them; it never decides labels.
2. Student evidence inputs contain text only and never contain gold labels.
3. Prediction targets retain mention-level offsets in JSON.
4. Evidence enters training only after strict source-grounding checks.
5. A merged RE evidence target is trainable only when every gold relation in
   the text has accepted evidence; partial relation targets are not trained.
6. Relation endpoints must already include offsets and match gold entity
   mentions exactly.

Input/output support JSON arrays and JSONL.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import logging
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

LOGGER = logging.getLogger("agument_data_stage1")
FORMAT_VERSION = "stage1_strict_v6"


DEFAULT_SCHEMA: Dict[str, Dict[str, str]] = {
    "entity_types": {
        "CROP": "作物、物种或作物类别，如 foxtail millet、maize、rice。",
        "VAR": "品种、材料、种质、品系、群体或亲本，如 晋谷21号、Yugu 1、RIL population。",
        "TRT": "性状、表型、农艺指标、品质或抗性，如 plant height、grain yield、drought tolerance。",
        "GST": "生长阶段或发育时期，如 seedling stage、flowering stage。",
        "GENE": "基因、等位基因、转录因子或基因家族名称。",
        "QTL": "QTL、数量性状位点或显式标注为 locus 的性状区间。",
        "MRK": "分子标记、SNP、SSR、InDel 或 marker haplotype。",
        "CHR": "染色体、连锁群或染色体区域，如 Chr1、chromosome 3。",
        "BM": "育种方法、遗传定位方法、关联分析方法、分子辅助选择方法或明确作为方法出现的统计/实验分析。",
        "CROSS": "明确杂交组合、亲本组合或组合公式，如 A×B。",
        "ABS": "非生物胁迫或环境处理，如 drought stress、salt stress、NaCl。",
        "BIS": "生物胁迫、病虫害或病原，如 rust disease、aphid、blast。"
    },
    "relation_types": {
        "CON": "包含、属于、别名、类别、来源或等价关系。",
        "USE": "使用、采用或通过某方法、材料、标记、基因或 QTL。",
        "HAS": "具有、表现或携带某性状、基因、QTL 或属性。",
        "AFF": "影响、调控、关联、响应或导致。",
        "OCI": "发生于、观测于或测量于某阶段、条件或上下文。",
        "LOI": "定位于、连锁于或映射到染色体、区间、QTL、标记或基因。"
    }
}

WEAK_TRIGGER_PHRASES = {
    "in", "of", "to", "by", "from", "from a", "through", "with",
    "via", "at", "on", "for", "as",
}

# For reference-mediated evidence we remain conservative: an accepted bridge
# must be explicitly copied from the passage rather than inferred by the model.
REFERENCE_BRIDGE_PATTERN = re.compile(
    r"\b(?:it|its|they|their|them|this|these|those|such|"
    r"the\s+(?:gene|protein|markers?|locus|qtl|trait|cultivar|"
    r"variety|line|material|allele|factor)s?)\b",
    flags=re.IGNORECASE,
)


# =============================================================================
# JSON / schema I/O
# =============================================================================

def load_data(path: str) -> List[Dict[str, Any]]:
    """Load JSON array, supported wrapper object, or JSONL records."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if p.suffix.lower() == ".jsonl":
        rows: List[Dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"JSONL line {lineno} is not a JSON object")
                rows.append(obj)
        return rows

    with p.open("r", encoding="utf-8") as handle:
        obj = json.load(handle)

    if isinstance(obj, list):
        if not all(isinstance(row, dict) for row in obj):
            raise ValueError("JSON array must contain objects only")
        return obj
    if isinstance(obj, dict):
        for key in ("data", "samples", "records", "train"):
            if isinstance(obj.get(key), list):
                if not all(isinstance(row, dict) for row in obj[key]):
                    raise ValueError(f"Field {key!r} must contain objects only")
                return obj[key]
        return [obj]
    raise ValueError("Dataset JSON must be an object or an array")


def save_data(records: Sequence[Dict[str, Any]], path: str) -> None:
    """Write JSON/JSONL records according to output suffix."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == ".jsonl":
        with destination.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    else:
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(list(records), handle, ensure_ascii=False, indent=2)


def load_schema(path: Optional[str]) -> Dict[str, Dict[str, str]]:
    """Load only label definitions; legacy relation constraints are ignored."""
    if not path:
        return json.loads(json.dumps(DEFAULT_SCHEMA, ensure_ascii=False))

    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Schema must be a JSON object")
    for key in ("entity_types", "relation_types"):
        if not isinstance(raw.get(key), dict) or not raw[key]:
            raise ValueError(f"Schema requires a non-empty {key!r} object")

    ignored = sorted(set(raw) - {"entity_types", "relation_types"})
    if ignored:
        LOGGER.warning("Ignoring unused Stage-1 schema fields: %s", ", ".join(ignored))

    return {
        "entity_types": {str(k): str(v) for k, v in raw["entity_types"].items()},
        "relation_types": {str(k): str(v) for k, v in raw["relation_types"].items()},
    }


# =============================================================================
# Strict source/gold validation
# =============================================================================

def stable_source_id(sample: Dict[str, Any], index: int, text: str) -> str:
    """Return a stable source id; explicit source IDs are recommended."""
    value = sample.get("id") or sample.get("uid") or sample.get("sample_id")
    if value not in (None, ""):
        return str(value)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return f"row_{index:06d}_{digest}"


def require_int(item: Dict[str, Any], field: str, context: str) -> int:
    """Read a required integer field with an informative error."""
    if field not in item:
        raise ValueError(f"{context}: missing required integer field {field!r}")
    try:
        return int(item[field])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: {field!r} must be an integer") from exc


def normalize_entity(entity: Any, text: str, context: str) -> Dict[str, Any]:
    """Validate one mention-level gold entity and preserve its exact offsets."""
    if not isinstance(entity, dict):
        raise ValueError(f"{context}: entity must be an object")
    span = entity.get("text")
    label = entity.get("label")
    if not isinstance(span, str) or not span:
        raise ValueError(f"{context}: non-empty 'text' is required")
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{context}: non-empty 'label' is required")
    start = require_int(entity, "start", context)
    end = require_int(entity, "end", context)
    if not (0 <= start < end <= len(text)):
        raise ValueError(f"{context}: invalid offsets [{start}:{end}] for text length {len(text)}")
    if text[start:end] != span:
        raise ValueError(
            f"{context}: offset mismatch, text[{start}:{end}]={text[start:end]!r} != {span!r}"
        )
    return {"start": start, "end": end, "text": span, "label": label.strip()}


def entity_key(entity: Dict[str, Any]) -> Tuple[int, int, str, str]:
    """Create an exact mention key used to validate relation endpoints."""
    return (entity["start"], entity["end"], entity["text"], entity["label"])


def normalize_relation(
    relation: Any,
    text: str,
    entity_keys: set[Tuple[int, int, str, str]],
    context: str,
) -> Dict[str, Any]:
    """Validate one mention-level gold relation and its endpoint offsets."""
    if not isinstance(relation, dict):
        raise ValueError(f"{context}: relation must be an object")

    for key in ("head", "head_type", "label", "tail", "tail_type"):
        if not isinstance(relation.get(key), str) or not relation[key].strip():
            raise ValueError(f"{context}: non-empty {key!r} is required")

    head_start = require_int(relation, "head_start", context)
    head_end = require_int(relation, "head_end", context)
    tail_start = require_int(relation, "tail_start", context)
    tail_end = require_int(relation, "tail_end", context)
    head, tail = relation["head"], relation["tail"]
    head_type, tail_type = relation["head_type"].strip(), relation["tail_type"].strip()
    label = relation["label"].strip()

    if not (0 <= head_start < head_end <= len(text)) or text[head_start:head_end] != head:
        raise ValueError(f"{context}: head offsets do not match head span")
    if not (0 <= tail_start < tail_end <= len(text)) or text[tail_start:tail_end] != tail:
        raise ValueError(f"{context}: tail offsets do not match tail span")
    if (head_start, head_end, head, head_type) not in entity_keys:
        raise ValueError(f"{context}: head mention/type does not exactly match entities")
    if (tail_start, tail_end, tail, tail_type) not in entity_keys:
        raise ValueError(f"{context}: tail mention/type does not exactly match entities")

    return {
        "head": head,
        "head_start": head_start,
        "head_end": head_end,
        "head_type": head_type,
        "label": label,
        "tail": tail,
        "tail_start": tail_start,
        "tail_end": tail_end,
        "tail_type": tail_type,
    }


def normalize_sample(sample: Any, index: int, schema: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    """Strictly normalize one source sample before any teacher request."""
    if not isinstance(sample, dict):
        raise ValueError("sample must be a JSON object")
    text = sample.get("text")
    if not isinstance(text, str) or not text:
        raise ValueError("missing non-empty 'text'")

    raw_entities = sample.get("entities")
    if not isinstance(raw_entities, list):
        raise ValueError("'entities' must be a list")
    entities = [
        normalize_entity(entity, text, f"sample[{index}].entities[{entity_index}]")
        for entity_index, entity in enumerate(raw_entities)
    ]
    unknown_entity_labels = sorted({entity["label"] for entity in entities} - set(schema["entity_types"]))
    if unknown_entity_labels:
        raise ValueError(f"unknown entity labels: {unknown_entity_labels}")

    entity_keys: set[Tuple[int, int, str, str]] = set()
    for entity in entities:
        key = entity_key(entity)
        if key in entity_keys:
            raise ValueError(f"duplicate entity annotation: {key}")
        entity_keys.add(key)
    entities.sort(key=lambda value: (value["start"], value["end"], value["label"], value["text"]))

    raw_relations = sample.get("relations", [])
    if raw_relations is None:
        raw_relations = []
    if not isinstance(raw_relations, list):
        raise ValueError("'relations' must be a list")
    relations = [
        normalize_relation(relation, text, entity_keys, f"sample[{index}].relations[{relation_index}]")
        for relation_index, relation in enumerate(raw_relations)
    ]
    unknown_relation_labels = sorted({relation["label"] for relation in relations} - set(schema["relation_types"]))
    if unknown_relation_labels:
        raise ValueError(f"unknown relation labels: {unknown_relation_labels}")

    relation_keys: set[Tuple[Any, ...]] = set()
    for relation in relations:
        key = (
            relation["head_start"], relation["head_end"], relation["head_type"],
            relation["label"], relation["tail_start"], relation["tail_end"], relation["tail_type"]
        )
        if key in relation_keys:
            raise ValueError(f"duplicate relation annotation: {key}")
        relation_keys.add(key)
    relations.sort(key=lambda value: (value["head_start"], value["tail_start"], value["label"]))

    return {
        "source_id": stable_source_id(sample, index, text),
        "raw_index": index,
        "text": text,
        "entities": entities,
        "relations": relations,
    }


def validate_dataset(
    raw_data: Sequence[Dict[str, Any]],
    schema: Dict[str, Dict[str, str]],
    max_errors: int = 50,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate all source records; failed input never reaches the API."""
    normalized: List[Dict[str, Any]] = []
    errors: List[str] = []
    seen_ids: set[str] = set()
    duplicate_ids: List[str] = []
    entity_counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()

    for index, raw_sample in enumerate(raw_data):
        try:
            sample = normalize_sample(raw_sample, index, schema)
            if sample["source_id"] in seen_ids:
                duplicate_ids.append(sample["source_id"])
            seen_ids.add(sample["source_id"])
            normalized.append(sample)
            entity_counts.update(entity["label"] for entity in sample["entities"])
            relation_counts.update(relation["label"] for relation in sample["relations"])
        except ValueError as exc:
            if len(errors) < max_errors:
                errors.append(f"sample[{index}]: {exc}")

    if duplicate_ids:
        errors.append(f"duplicate source IDs: {sorted(set(duplicate_ids))[:10]}")

    has_entity = sum(bool(sample["entities"]) for sample in normalized)
    has_relation = sum(bool(sample["relations"]) for sample in normalized)
    relation_count = sum(len(sample["relations"]) for sample in normalized)

    report = {
        "raw_samples": len(raw_data),
        "valid_samples": len(normalized),
        "invalid_samples": len(raw_data) - len(normalized),
        "entities": sum(entity_counts.values()),
        "relations": sum(relation_counts.values()),
        "source_samples_with_entities": has_entity,
        "source_samples_with_relations": has_relation,
        "entity_label_counts": dict(sorted(entity_counts.items())),
        "relation_label_counts": dict(sorted(relation_counts.items())),
        "estimated_student_records_both_mode": 2 * has_entity + 2 * has_relation,
        "estimated_teacher_api_calls_both_mode_at_k1": has_entity + relation_count,
        "errors": errors,
    }
    return normalized, report


# =============================================================================
# Student targets and teacher prompts
# =============================================================================

def format_schema_entries(entries: Dict[str, str]) -> str:
    """Format type definitions for the teacher prompt."""
    return "\n".join(f"- {label}: {description}" for label, description in entries.items())


def linearize_gold_entities(entities: Sequence[Dict[str, Any]]) -> str:
    """Serialize gold entities for teacher-only conditioning."""
    return "\n\n".join(
        f"[ENTITY] {entity['text']}\n"
        f"[TYPE] {entity['label']}\n"
        f"[START] {entity['start']}\n"
        f"[END] {entity['end']}"
        for entity in entities
    )


def linearize_gold_relation(relation: Dict[str, Any]) -> str:
    """Serialize exactly one gold relation for teacher-only conditioning."""
    return (
        f"[HEAD] {relation['head']}\n"
        f"[HEAD_TYPE] {relation['head_type']}\n"
        f"[HEAD_START] {relation['head_start']}\n"
        f"[HEAD_END] {relation['head_end']}\n"
        f"[RELATION] {relation['label']}\n"
        f"[TAIL] {relation['tail']}\n"
        f"[TAIL_TYPE] {relation['tail_type']}\n"
        f"[TAIL_START] {relation['tail_start']}\n"
        f"[TAIL_END] {relation['tail_end']}"
    )


def build_predict_input(text: str, task_family: str) -> str:
    """Build a text-only prediction input."""
    if task_family == "ner":
        return f"[TASK] extract entities\n[TEXT]\n{text}"
    if task_family == "re":
        return f"[TASK] extract relations\n[TEXT]\n{text}"
    raise ValueError(f"Unsupported task family: {task_family}")


def build_evidence_input(text: str, task_family: str) -> str:
    """Build a text-only evidence input; no gold annotation is exposed."""
    if task_family == "ner":
        return f"[TASK] generate entity evidence\n[TEXT]\n{text}"
    if task_family == "re":
        return f"[TASK] generate relation evidence\n[TEXT]\n{text}"
    raise ValueError(f"Unsupported task family: {task_family}")


def build_predict_target(sample: Dict[str, Any], task_family: str) -> str:
    """Build an offset-bearing JSON gold prediction target."""
    if task_family == "ner":
        target = {"entities": sample["entities"], "relations": []}
    elif task_family == "re":
        target = {"entities": [], "relations": sample["relations"]}
    else:
        raise ValueError(f"Unsupported task family: {task_family}")
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))


def build_ner_teacher_prompt(sample: Dict[str, Any], schema: Dict[str, Dict[str, str]]) -> str:
    """Create the teacher-only gold-conditioned NER evidence prompt."""
    return f"""You are an agricultural named-entity evidence annotator.

The annotations below are GOLD and fixed. Explain them only. Do not add,
remove, merge, split, rename, or relabel entities. Copy entity text, label,
START, and END exactly as provided.

Text:
{sample['text']}

Gold entities:
{linearize_gold_entities(sample['entities'])}

Entity type definitions:
{format_schema_entries(schema['entity_types'])}

Return exactly one block per gold entity, in the same order.
- EVIDENCE_SPAN must exactly copy the gold mention.
- CONTEXT_TRIGGER must be an exact contiguous phrase copied from Text and local
  to the mention it explains.
- BOUNDARY_REASON must be one concise reason based only on the copied span,
  local words in Text, or the supplied label definition.
- Do not add external facts, expand an acronym that Text does not expand, add
  scientific names, or add causal claims.

Use exactly this format:

[ENTITY] <gold entity text>
[TYPE] <gold type>
[START] <exact gold start>
[END] <exact gold end>
[EVIDENCE_SPAN] <exact gold entity text copied from text>
[CONTEXT_TRIGGER] <exact contiguous local phrase copied from text>
[BOUNDARY_REASON] <one concise source-grounded boundary/type reason>
"""


def build_re_teacher_prompt(
    sample: Dict[str, Any],
    relation: Dict[str, Any],
    schema: Dict[str, Dict[str, str]],
) -> str:
    """Create a teacher-only prompt for one gold relation.

    V6 supports explicit reference bridges both within one sentence and across
    adjacent sentences, while still requiring a contiguous source passage that
    contains the exact gold HEAD and TAIL mentions at their annotated offsets.
    """
    return f"""You are an agricultural relation evidence annotator.

The relation below is GOLD and fixed. Explain it only. Do not add, remove,
merge, split, rename, reverse, or relabel the relation. Copy every mention
offset and label exactly as provided.

Text:
{sample['text']}

Gold relation:
{linearize_gold_relation(relation)}

Relation type definitions:
{format_schema_entries(schema['relation_types'])}

Return exactly one evidence block for this relation.
- EVIDENCE_PASSAGE must be the shortest exact contiguous substring copied from
  Text that supports this relation and covers the exact literal HEAD and TAIL
  mentions specified by their gold offsets.
- EVIDENCE_PASSAGE may span adjacent sentences only when needed to include an
  explicit reference bridge in Text, such as "It", "Its", "these markers",
  "the gene", "the gene's", or "this locus".
- REFERENCE_BRIDGE may be used for either same-sentence or cross-sentence
  anaphoric reference. If the relation is expressed directly without a
  referring phrase, output REFERENCE_BRIDGE as NONE.
- If a referring phrase such as "the gene's" is needed, EVIDENCE_PASSAGE must
  still include the original exact gold argument mention as well as the
  referring phrase. A bridge never replaces the required HEAD or TAIL mention.
- For example, for a relation between "positional cloning" and "Dw6" in
  "identifying Dw6 ... determining the gene's nature through positional cloning",
  copy a passage containing both "Dw6" and "positional cloning", and set
  REFERENCE_BRIDGE to "the gene's".
- Do not use a multi-sentence passage merely because the same entity name
  occurs again later. A later repeated mention is not evidence for a relation
  stated about an earlier mention unless Text contains an explicit bridge.
- Never use "..." in EVIDENCE_PASSAGE.
- TRIGGER must be the shortest informative contiguous phrase inside
  EVIDENCE_PASSAGE that expresses this relation.
- Do not output isolated connectors such as "in", "of", "from", "from a",
  "through", "with", "via", "at", "on", "by", "to", or "for" as TRIGGER.
- Good trigger patterns include "(ABI5)", "from a barley diallel study",
  "in oat germplasm", "through positional cloning", and "increases".
- Do not infer a relation from co-occurrence alone.
- RELATION_REASON must rely only on literal evidence in EVIDENCE_PASSAGE,
  REFERENCE_BRIDGE, and the supplied relation definition; do not introduce
  external facts.

Use exactly this format:

[HEAD] <gold head>
[HEAD_TYPE] <gold head type>
[HEAD_START] <exact gold head start>
[HEAD_END] <exact gold head end>
[RELATION] <gold relation>
[TAIL] <gold tail>
[TAIL_TYPE] <gold tail type>
[TAIL_START] <exact gold tail start>
[TAIL_END] <exact gold tail end>
[EVIDENCE_PASSAGE] <shortest exact source passage covering both gold arguments>
[REFERENCE_BRIDGE] <exact source-copied referring phrase used, or NONE>
[TRIGGER] <shortest informative source phrase expressing the relation>
[RELATION_REASON] <one concise source-grounded reason>
"""


# =============================================================================
# OpenAI-compatible single-teacher client
# =============================================================================

@dataclass(frozen=True)
class TeacherConfig:
    """Configuration for one OpenAI-compatible teacher endpoint."""

    model: str
    api_key: str
    base_url: str
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 1800
    timeout: int = 120
    max_retries: int = 3
    retry_sleep: float = 2.0


class TeacherClient:
    """Minimal OpenAI-compatible /chat/completions client."""

    def __init__(self, config: TeacherConfig):
        self.cfg = config
        self.endpoint = config.base_url.rstrip("/") + "/chat/completions"

    def generate(self, prompt: str, temperature: Optional[float] = None) -> str:
        """Generate one teacher evidence candidate with exponential backoff."""
        payload = {
            "model": self.cfg.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Output only strict source-grounded evidence blocks in the requested format.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_tokens,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.api_key}"}
        last_error: Optional[Exception] = None

        for attempt in range(self.cfg.max_retries):
            request = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.cfg.timeout) as response:
                    obj = json.loads(response.read().decode("utf-8"))
                return str(obj["choices"][0]["message"]["content"]).strip()
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt + 1 >= self.cfg.max_retries:
                    break
                wait = self.cfg.retry_sleep * (2 ** attempt) + random.uniform(0.0, 0.5)
                LOGGER.warning(
                    "Teacher request failed (%s/%s): %s; retrying in %.2fs",
                    attempt + 1, self.cfg.max_retries, exc, wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"Teacher request failed after {self.cfg.max_retries} attempts: {last_error}")


# =============================================================================
# Evidence parsing and strict scoring
# =============================================================================

def extract_tag(block: str, tag: str) -> str:
    """Extract one bracket-tag field from an evidence block."""
    pattern = rf"\[{re.escape(tag)}\]\s*(.*?)(?=\n\[|$)"
    match = re.search(pattern, block, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""


def parse_int_tag(block: str, tag: str) -> Optional[int]:
    """Extract an integer bracket-tag value, returning None if malformed."""
    value = extract_tag(block, tag)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def split_blocks(evidence: str, anchor: str) -> List[str]:
    """Split repeated structured blocks using their first tag."""
    chunks = re.split(rf"(?=\[{re.escape(anchor)}\])", evidence or "")
    return [
        chunk.strip()
        for chunk in chunks
        if chunk.strip() and re.search(rf"\[{re.escape(anchor)}\]", chunk, flags=re.IGNORECASE)
    ]


def find_all_spans(text: str, substring: str) -> List[Tuple[int, int]]:
    """Find every exact substring occurrence in text."""
    if not substring:
        return []
    locations: List[Tuple[int, int]] = []
    start = 0
    while True:
        position = text.find(substring, start)
        if position < 0:
            return locations
        locations.append((position, position + len(substring)))
        start = position + 1


def clamp01(value: float) -> float:
    """Keep diagnostic component scores in their documented [0, 1] range."""
    return max(0.0, min(1.0, float(value)))


def structural_format_score(
    blocks: Sequence[str],
    required_tags: Sequence[str],
    expected_blocks: int,
) -> float:
    """Score required-field completeness while penalizing extra/missing blocks."""
    if expected_blocks <= 0 or not required_tags:
        return 0.0
    actual_blocks = len(blocks)
    if actual_blocks == 0:
        return 0.0
    hits = sum(bool(extract_tag(block, tag)) for block in blocks for tag in required_tags)
    completeness = hits / (max(actual_blocks, expected_blocks) * len(required_tags))
    count_alignment = min(actual_blocks, expected_blocks) / max(actual_blocks, expected_blocks)
    return clamp01(completeness * count_alignment)


def concise_score(text: str, per_block_limit: int, number_of_blocks: int) -> float:
    """Penalize very verbose evidence targets while permitting short reasons."""
    limit = max(per_block_limit * max(number_of_blocks, 1), per_block_limit)
    overflow = max(0, len(text) - limit)
    return clamp01(1.0 - overflow / limit)


def is_local_trigger(text: str, trigger: str, entity: Dict[str, Any], window: int = 60) -> bool:
    """Check whether an entity trigger is an exact source phrase near the mention."""
    if not trigger:
        return False
    local_start = max(0, entity["start"] - window)
    local_end = min(len(text), entity["end"] + window)
    return any(
        trigger_start < local_end and trigger_end > local_start
        for trigger_start, trigger_end in find_all_spans(text, trigger)
    )


def score_ner_evidence(evidence: str, sample: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly validate NER evidence for all gold entities in one source text."""
    gold = sample["entities"]
    blocks = split_blocks(evidence, "ENTITY")
    required = ["ENTITY", "TYPE", "START", "END", "EVIDENCE_SPAN", "CONTEXT_TRIGGER", "BOUNDARY_REASON"]
    format_score = structural_format_score(blocks, required, len(gold))

    matched: set[Tuple[int, int, str, str]] = set()
    grounded = 0
    diagnostics: List[str] = []
    for index, block in enumerate(blocks):
        key = (
            parse_int_tag(block, "START"),
            parse_int_tag(block, "END"),
            extract_tag(block, "ENTITY"),
            extract_tag(block, "TYPE"),
        )
        entity = next(
            (gold_entity for gold_entity in gold if entity_key(gold_entity) == key),
            None,
        )
        if entity is None:
            diagnostics.append(f"block[{index}] does not exactly match a gold entity mention")
            continue
        if key in matched:
            diagnostics.append(f"block[{index}] duplicates a gold entity mention")
            continue
        matched.add(key)

        span = extract_tag(block, "EVIDENCE_SPAN")
        trigger = extract_tag(block, "CONTEXT_TRIGGER")
        span_ok = span == entity["text"] and sample["text"][entity["start"]:entity["end"]] == span
        trigger_ok = is_local_trigger(sample["text"], trigger, entity)
        if span_ok and trigger_ok:
            grounded += 1
        else:
            if not span_ok:
                diagnostics.append(f"block[{index}] EVIDENCE_SPAN or offsets are not exact")
            if not trigger_ok:
                diagnostics.append(f"block[{index}] CONTEXT_TRIGGER is not an exact local source phrase")

    coverage_score = clamp01(len(matched) / max(len(gold), 1))
    grounding_score = clamp01(grounded / max(len(gold), 1))
    compact_score = concise_score(evidence, per_block_limit=420, number_of_blocks=len(gold))
    total = clamp01(0.25 * format_score + 0.30 * coverage_score + 0.40 * grounding_score + 0.05 * compact_score)
    strict_pass = (
        len(blocks) == len(gold)
        and len(matched) == len(gold)
        and grounded == len(gold)
        and not diagnostics
    )
    return {
        "total": round(total, 6),
        "format": round(format_score, 6),
        "coverage": round(coverage_score, 6),
        "grounding": round(grounding_score, 6),
        "concise": round(compact_score, 6),
        "trigger_quality": 0.0,
        "strict_pass": strict_pass,
        "diagnostics": diagnostics,
    }


def relation_match(block: str, relation: Dict[str, Any]) -> bool:
    """Test whether a relation evidence block copies one gold relation exactly."""
    return (
        extract_tag(block, "HEAD") == relation["head"]
        and extract_tag(block, "HEAD_TYPE") == relation["head_type"]
        and parse_int_tag(block, "HEAD_START") == relation["head_start"]
        and parse_int_tag(block, "HEAD_END") == relation["head_end"]
        and extract_tag(block, "RELATION") == relation["label"]
        and extract_tag(block, "TAIL") == relation["tail"]
        and extract_tag(block, "TAIL_TYPE") == relation["tail_type"]
        and parse_int_tag(block, "TAIL_START") == relation["tail_start"]
        and parse_int_tag(block, "TAIL_END") == relation["tail_end"]
    )


def normalize_trigger_phrase(trigger: str) -> str:
    """Normalize a trigger for heuristic quality checking only."""
    return re.sub(r"\s+", " ", trigger.strip().lower().strip(".,;:"))


def relation_trigger_quality(trigger: str, relation: Dict[str, Any]) -> Tuple[float, bool]:
    """Score an already source-grounded trigger and reject weak connectors."""
    normalized = normalize_trigger_phrase(trigger)
    content = re.sub(r"[\W_]+", "", normalized, flags=re.UNICODE)
    if len(content) < 2 or normalized in WEAK_TRIGGER_PHRASES:
        return 0.0, False

    length_component = min(0.82, 0.42 + 0.025 * min(len(content), 16))
    argument_bonus = 0.0
    if relation["head"] in trigger:
        argument_bonus += 0.09
    if relation["tail"] in trigger:
        argument_bonus += 0.09
    return min(1.0, length_component + argument_bonus), True


def source_sentence_spans(text: str) -> List[Tuple[int, int]]:
    """Approximate adjacent sentence spans while avoiding initials such as 'E. graminis'."""
    spans: List[Tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9])", text):
        end = match.start()
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def sentence_index_for_offset(text: str, offset: int) -> Optional[int]:
    for index, (start, end) in enumerate(source_sentence_spans(text)):
        if start <= offset < end:
            return index
    return None


def relation_is_cross_sentence(text: str, relation: Dict[str, Any]) -> bool:
    """True when the two gold mention offsets occur in different source sentences."""
    head_sentence = sentence_index_for_offset(text, relation["head_start"])
    tail_sentence = sentence_index_for_offset(text, relation["tail_start"])
    return head_sentence is not None and tail_sentence is not None and head_sentence != tail_sentence


def reference_bridge_ok(
    passage: str,
    bridge: str,
    cross_sentence: bool,
) -> Tuple[bool, str]:
    """Validate an explicit textual reference bridge.

    V6 rule:
    - A same-sentence relation may use NONE or an explicit copied bridge such
      as "the gene's".
    - A cross-sentence relation must use an explicit copied bridge.
    - Any non-NONE bridge must be an accepted referring expression literally
      present inside EVIDENCE_PASSAGE.
    """
    normalized = bridge.strip()
    is_none = not normalized or normalized.upper() == "NONE"

    if is_none:
        if cross_sentence:
            return False, "cross-sentence evidence requires an explicit REFERENCE_BRIDGE"
        return True, ""

    if normalized not in passage:
        return False, "REFERENCE_BRIDGE is not an exact substring of EVIDENCE_PASSAGE"
    if not REFERENCE_BRIDGE_PATTERN.search(normalized):
        return False, "REFERENCE_BRIDGE is not an accepted explicit referring expression"
    return True, ""


def score_re_evidence(evidence: str, sample: Dict[str, Any], relation: Dict[str, Any]) -> Dict[str, Any]:
    """Validate evidence for exactly one gold relation using source passages.

    Same-sentence evidence may contain a source-copied explicit bridge
    (for example, "the gene's"). Cross-sentence evidence is accepted only
    when a valid source-copied bridge (for example, "Its" or "these markers")
    links the relation-bearing context.
    """
    text = sample["text"]
    blocks = split_blocks(evidence, "HEAD")
    required = [
        "HEAD", "HEAD_TYPE", "HEAD_START", "HEAD_END", "RELATION", "TAIL",
        "TAIL_TYPE", "TAIL_START", "TAIL_END", "EVIDENCE_PASSAGE",
        "REFERENCE_BRIDGE", "TRIGGER", "RELATION_REASON",
    ]
    format_score = structural_format_score(blocks, required, expected_blocks=1)

    diagnostics: List[str] = []
    grounded = 0
    trigger_quality = 0.0
    relation_copied = len(blocks) == 1 and relation_match(blocks[0], relation)
    if relation_copied:
        block = blocks[0]
        passage = extract_tag(block, "EVIDENCE_PASSAGE")
        bridge = extract_tag(block, "REFERENCE_BRIDGE")
        trigger = extract_tag(block, "TRIGGER")
        passage_ok = bool(passage) and passage in text and "..." not in passage and "…" not in passage

        covers_mentions = False
        if passage_ok:
            covers_mentions = any(
                start <= relation["head_start"] <= relation["head_end"] <= end
                and start <= relation["tail_start"] <= relation["tail_end"] <= end
                for start, end in find_all_spans(text, passage)
            )
        arguments_ok = covers_mentions and relation["head"] in passage and relation["tail"] in passage
        trigger_inside = bool(trigger) and passage_ok and trigger in passage
        trigger_quality, trigger_is_informative = (
            relation_trigger_quality(trigger, relation) if trigger_inside else (0.0, False)
        )
        bridge_valid, bridge_error = reference_bridge_ok(
            passage=passage,
            bridge=bridge,
            cross_sentence=relation_is_cross_sentence(text, relation),
        )

        if passage_ok and arguments_ok and trigger_inside and trigger_is_informative and bridge_valid:
            grounded = 1
        else:
            if not passage_ok:
                diagnostics.append("EVIDENCE_PASSAGE is not an exact contiguous source substring")
            elif not arguments_ok:
                diagnostics.append("EVIDENCE_PASSAGE does not cover the exact gold head/tail mentions")
            if not trigger_inside:
                diagnostics.append("TRIGGER is not inside EVIDENCE_PASSAGE")
            elif not trigger_is_informative:
                diagnostics.append(f"TRIGGER {trigger!r} is an uninformative connector")
            if not bridge_valid:
                diagnostics.append(bridge_error)
    else:
        diagnostics.append("evidence must contain exactly one block that exactly matches the gold relation")

    coverage_score = 1.0 if relation_copied else 0.0
    grounding_score = float(grounded)
    compact_score = concise_score(evidence, per_block_limit=900, number_of_blocks=1)
    total = clamp01(
        0.20 * format_score
        + 0.25 * coverage_score
        + 0.35 * grounding_score
        + 0.05 * compact_score
        + 0.15 * trigger_quality
    )
    strict_pass = coverage_score == 1.0 and grounded == 1 and not diagnostics
    return {
        "total": round(total, 6),
        "format": round(format_score, 6),
        "coverage": round(coverage_score, 6),
        "grounding": round(grounding_score, 6),
        "concise": round(compact_score, 6),
        "trigger_quality": round(trigger_quality, 6),
        "strict_pass": strict_pass,
        "diagnostics": diagnostics,
    }


# =============================================================================
# Teacher sampling and candidate selection
# =============================================================================

def choose_temperature(base: float, jitter: float, job_seed: int, sample_index: int) -> float:
    """Choose reproducible per-sample temperatures when jitter is enabled."""
    if jitter <= 0:
        return base
    rng = random.Random(job_seed + sample_index)
    return max(0.0, min(2.0, rng.uniform(base - jitter, base + jitter)))


def generate_k_ner_evidence(
    client: TeacherClient,
    sample: Dict[str, Any],
    schema: Dict[str, Dict[str, str]],
    k: int,
    min_score: float,
    temperature_jitter: float,
    seed: int,
) -> Dict[str, Any]:
    """Generate and select K NER evidence candidates for one source text."""
    return generate_k_evidence(
        client=client,
        prompt=build_ner_teacher_prompt(sample, schema),
        scorer=lambda evidence: score_ner_evidence(evidence, sample),
        k=k,
        min_score=min_score,
        temperature_jitter=temperature_jitter,
        seed=seed + sample["raw_index"] * 17,
    )


def generate_k_re_evidence(
    client: TeacherClient,
    sample: Dict[str, Any],
    relation: Dict[str, Any],
    relation_index: int,
    schema: Dict[str, Dict[str, str]],
    k: int,
    min_score: float,
    temperature_jitter: float,
    seed: int,
) -> Dict[str, Any]:
    """Generate and select K evidence candidates for one gold relation."""
    return generate_k_evidence(
        client=client,
        prompt=build_re_teacher_prompt(sample, relation, schema),
        scorer=lambda evidence: score_re_evidence(evidence, sample, relation),
        k=k,
        min_score=min_score,
        temperature_jitter=temperature_jitter,
        seed=seed + sample["raw_index"] * 17 + relation_index * 1009,
    )


def generate_k_evidence(
    client: TeacherClient,
    prompt: str,
    scorer: Any,
    k: int,
    min_score: float,
    temperature_jitter: float,
    seed: int,
) -> Dict[str, Any]:
    """Generate K candidates, accept only strict passes, and choose the best."""
    candidates: List[Dict[str, Any]] = []
    errors = 0
    for candidate_index in range(max(1, k)):
        temperature = choose_temperature(client.cfg.temperature, temperature_jitter, seed, candidate_index)
        try:
            evidence = client.generate(prompt, temperature=temperature)
            score = scorer(evidence)
            accepted = bool(score["strict_pass"] and score["total"] >= min_score)
            candidates.append({
                "sample_index": candidate_index,
                "source": "teacher",
                "temperature": temperature,
                "accepted": accepted,
                "score": score["total"],
                "format_score": score["format"],
                "coverage_score": score["coverage"],
                "grounding_score": score["grounding"],
                "concise_score": score["concise"],
                "trigger_quality_score": score.get("trigger_quality", 0.0),
                "diagnostics": score["diagnostics"],
                "text": evidence,
            })
        except Exception as exc:
            errors += 1
            candidates.append({
                "sample_index": candidate_index,
                "source": "teacher_error",
                "temperature": temperature,
                "accepted": False,
                "score": 0.0,
                "format_score": 0.0,
                "coverage_score": 0.0,
                "grounding_score": 0.0,
                "concise_score": 0.0,
                "trigger_quality_score": 0.0,
                "diagnostics": [str(exc)],
                "text": "",
            })

    accepted = [candidate for candidate in candidates if candidate["accepted"]]
    if accepted:
        accepted.sort(
            key=lambda candidate: (
                candidate["score"],
                candidate["trigger_quality_score"],
                candidate["grounding_score"],
                candidate["coverage_score"],
            ),
            reverse=True,
        )
        best = accepted[0]
        return {
            "evidence_target": best["text"],
            "evidence_status": "accepted",
            "evidence_score": best["score"],
            "evidence_score_detail": {
                "total": best["score"],
                "format": best["format_score"],
                "coverage": best["coverage_score"],
                "grounding": best["grounding_score"],
                "concise": best["concise_score"],
                "trigger_quality": best["trigger_quality_score"],
            },
            "selected_candidate_index": best["sample_index"],
            "candidates": candidates,
        }

    status = "api_failed" if errors == max(1, k) else "rejected_all_candidates"
    return {
        "evidence_target": "",
        "evidence_status": status,
        "evidence_score": 0.0,
        "evidence_score_detail": {},
        "selected_candidate_index": None,
        "candidates": candidates,
    }


# =============================================================================
# Student-facing record assembly
# =============================================================================

def make_output_id(source_id: str, task_type: str) -> str:
    """Create one stable output identifier for one student-facing task."""
    return f"{source_id}_{task_type}"


def build_jobs(samples: Sequence[Dict[str, Any]], task_mode: str) -> List[Tuple[Dict[str, Any], str]]:
    """Build student records, avoiding identical-input/different-target evidence."""
    jobs: List[Tuple[Dict[str, Any], str]] = []
    for sample in samples:
        if task_mode in ("both", "ner") and sample["entities"]:
            jobs.extend([(sample, "ner_predict"), (sample, "ner_evidence")])
        if task_mode in ("both", "re") and sample["relations"]:
            jobs.extend([(sample, "re_predict"), (sample, "re_evidence")])
    return jobs


def prediction_record(sample: Dict[str, Any], task_type: str, client: TeacherClient) -> Dict[str, Any]:
    """Build one direct gold prediction supervision record; teacher is not called."""
    family = "ner" if task_type == "ner_predict" else "re"
    return {
        "id": make_output_id(sample["source_id"], task_type),
        "source_id": sample["source_id"],
        "raw_index": sample["raw_index"],
        "text": sample["text"],
        "task_type": task_type,
        "gold_entities": sample["entities"],
        "gold_relations": sample["relations"],
        "predict_input": build_predict_input(sample["text"], family),
        "predict_target": build_predict_target(sample, family),
        "evidence_input": "",
        "evidence_target": "",
        "evidence_status": "not_applicable",
        "evidence_score": 0.0,
        "evidence_score_detail": {},
        "selected_candidate_index": None,
        "teacher": {
            "mode": "not_used_for_prediction",
            "model": client.cfg.model,
            "evidence_k": 0,
            "temperature": client.cfg.temperature,
        },
        "loss_weights": {"predict": 1.0, "evidence": 0.0},
        "stage": "stage1_gold_k_sampled_evidence",
        "format_version": FORMAT_VERSION,
    }


def summarize_relation_selection(
    relation: Dict[str, Any],
    relation_index: int,
    selection: Dict[str, Any],
    save_all_candidates: bool,
) -> Dict[str, Any]:
    """Preserve auditing information for relation-level teacher generation."""
    summary: Dict[str, Any] = {
        "relation_index": relation_index,
        "relation": relation,
        "evidence_status": selection["evidence_status"],
        "evidence_score": selection["evidence_score"],
        "evidence_score_detail": selection["evidence_score_detail"],
        "selected_candidate_index": selection["selected_candidate_index"],
    }
    if save_all_candidates:
        summary["candidates"] = selection["candidates"]
    return summary


def aggregate_re_evidence(
    sample: Dict[str, Any],
    client: TeacherClient,
    schema: Dict[str, Dict[str, str]],
    evidence_k: int,
    min_re_score: float,
    temperature_jitter: float,
    seed: int,
    save_all_candidates: bool,
) -> Dict[str, Any]:
    """Select evidence per relation internally, then merge all accepted blocks.

    Training uses the merged target only when all relations in the source text
    have accepted evidence. This prevents text-only evidence inputs from being
    paired with incomplete or contradictory targets.
    """
    selections: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    for relation_index, relation in enumerate(sample["relations"]):
        selection = generate_k_re_evidence(
            client=client,
            sample=sample,
            relation=relation,
            relation_index=relation_index,
            schema=schema,
            k=evidence_k,
            min_score=min_re_score,
            temperature_jitter=temperature_jitter,
            seed=seed,
        )
        selections.append(selection)
        summaries.append(summarize_relation_selection(relation, relation_index, selection, save_all_candidates))

    all_accepted = bool(selections) and all(selection["evidence_status"] == "accepted" for selection in selections)
    all_api_failed = bool(selections) and all(selection["evidence_status"] == "api_failed" for selection in selections)
    if not all_accepted:
        return {
            "evidence_target": "",
            "evidence_status": "api_failed" if all_api_failed else "rejected_some_relations",
            "evidence_score": 0.0,
            "evidence_score_detail": {},
            "selected_candidate_index": None,
            "relation_evidence_audit": summaries,
        }

    details = [selection["evidence_score_detail"] for selection in selections]
    return {
        "evidence_target": "\n\n".join(selection["evidence_target"].strip() for selection in selections),
        "evidence_status": "accepted",
        "evidence_score": round(sum(selection["evidence_score"] for selection in selections) / len(selections), 6),
        "evidence_score_detail": {
            key: round(sum(float(detail.get(key, 0.0)) for detail in details) / len(details), 6)
            for key in ("total", "format", "coverage", "grounding", "concise", "trigger_quality")
        },
        "selected_candidate_index": None,
        "relation_evidence_audit": summaries,
    }


def evidence_record(
    sample: Dict[str, Any],
    task_type: str,
    client: TeacherClient,
    schema: Dict[str, Dict[str, str]],
    evidence_k: int,
    min_ner_score: float,
    min_re_score: float,
    temperature_jitter: float,
    seed: int,
    save_all_candidates: bool,
) -> Dict[str, Any]:
    """Build one evidence task record for NER or the aggregated RE task."""
    if task_type == "ner_evidence":
        family = "ner"
        selection = generate_k_ner_evidence(
            client, sample, schema, evidence_k, min_ner_score, temperature_jitter, seed
        )
        audit: Dict[str, Any] = {}
        if save_all_candidates:
            audit["evidence_candidates"] = selection["candidates"]
        calls_per_text = evidence_k
    elif task_type == "re_evidence":
        family = "re"
        selection = aggregate_re_evidence(
            sample, client, schema, evidence_k, min_re_score, temperature_jitter, seed, save_all_candidates
        )
        audit = {"relation_evidence_audit": selection["relation_evidence_audit"]}
        calls_per_text = evidence_k * len(sample["relations"])
    else:
        raise ValueError(f"Unsupported evidence task: {task_type}")

    record: Dict[str, Any] = {
        "id": make_output_id(sample["source_id"], task_type),
        "source_id": sample["source_id"],
        "raw_index": sample["raw_index"],
        "text": sample["text"],
        "task_type": task_type,
        "gold_entities": sample["entities"],
        "gold_relations": sample["relations"],
        "predict_input": "",
        "predict_target": "",
        "evidence_input": build_evidence_input(sample["text"], family),
        "evidence_target": selection["evidence_target"],
        "evidence_status": selection["evidence_status"],
        "evidence_score": selection["evidence_score"],
        "evidence_score_detail": selection["evidence_score_detail"],
        "selected_candidate_index": selection["selected_candidate_index"],
        "teacher": {
            "mode": "single_teacher",
            "model": client.cfg.model,
            "evidence_k": evidence_k,
            "temperature": client.cfg.temperature,
            "teacher_calls_per_text": calls_per_text,
        },
        "loss_weights": {
            "predict": 0.0,
            "evidence": 1.0 if selection["evidence_status"] == "accepted" else 0.0,
        },
        "stage": "stage1_gold_k_sampled_evidence",
        "format_version": FORMAT_VERSION,
    }
    record.update(audit)
    return record


def augment_one_task(
    sample: Dict[str, Any],
    task_type: str,
    client: TeacherClient,
    schema: Dict[str, Dict[str, str]],
    evidence_k: int,
    min_ner_score: float,
    min_re_score: float,
    temperature_jitter: float,
    seed: int,
    save_all_candidates: bool,
) -> Dict[str, Any]:
    """Dispatch one student-facing prediction or evidence job."""
    if task_type in ("ner_predict", "re_predict"):
        return prediction_record(sample, task_type, client)
    return evidence_record(
        sample, task_type, client, schema, evidence_k, min_ner_score, min_re_score,
        temperature_jitter, seed, save_all_candidates,
    )


# =============================================================================
# Dataset-level multithreaded execution and resume
# =============================================================================

def augment_dataset(
    dataset_path: str,
    output_path: str,
    client: TeacherClient,
    schema: Dict[str, Dict[str, str]],
    evidence_k: int,
    task_mode: str,
    num_workers: int,
    batch_size: int,
    resume: bool,
    retry_rejected_on_resume: bool,
    min_ner_score: float,
    min_re_score: float,
    temperature_jitter: float,
    seed: int,
    save_all_candidates: bool,
    max_samples: Optional[int],
) -> List[Dict[str, Any]]:
    """Validate source data, execute jobs in parallel, checkpoint, and save."""
    raw = load_data(dataset_path)
    if max_samples is not None:
        raw = raw[:max_samples]
    samples, report = validate_dataset(raw, schema)
    LOGGER.info("Validation: %s", json.dumps(report, ensure_ascii=False))
    if report["invalid_samples"] or report["errors"]:
        raise ValueError("Dataset validation failed before API calls")

    jobs = build_jobs(samples, task_mode)

    def job_key(job: Tuple[Dict[str, Any], str]) -> str:
        sample, task_type = job
        return make_output_id(sample["source_id"], task_type)

    prior: Dict[str, Dict[str, Any]] = {}
    if resume and Path(output_path).exists():
        for record in load_data(output_path):
            identifier = str(record.get("id", ""))
            if identifier:
                prior[identifier] = record

    pending: List[Tuple[Dict[str, Any], str]] = []
    for job in jobs:
        existing = prior.get(job_key(job))
        current = bool(existing and existing.get("format_version") == FORMAT_VERSION)
        completed = bool(
            current
            and existing.get("evidence_status") in {"accepted", "not_applicable"}
        )
        if completed or (current and not retry_rejected_on_resume):
            continue
        pending.append(job)

    LOGGER.info("Student records=%s; pending=%s; K=%s; workers=%s", len(jobs), len(pending), evidence_k, num_workers)

    def work(job: Tuple[Dict[str, Any], str]) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        sample, task_type = job
        identifier = job_key(job)
        try:
            record = augment_one_task(
                sample, task_type, client, schema, evidence_k, min_ner_score, min_re_score,
                temperature_jitter, seed, save_all_candidates,
            )
            return identifier, record, None
        except Exception as exc:
            return identifier, None, str(exc)

    num_workers = max(1, int(num_workers))
    batch_size = max(1, int(batch_size))
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            calls = [executor.submit(work, job) for job in batch]
            for completed_call in futures.as_completed(calls):
                identifier, record, error = completed_call.result()
                if error:
                    LOGGER.error("Failed job %s: %s", identifier, error)
                elif record is not None:
                    prior[identifier] = record

        ordered = [prior[job_key(job)] for job in jobs if job_key(job) in prior]
        save_data(ordered, output_path)
        LOGGER.info("Checkpoint: %s/%s pending records processed", min(offset + batch_size, len(pending)), len(pending))

    ordered = [prior[job_key(job)] for job in jobs if job_key(job) in prior]
    save_data(ordered, output_path)
    return ordered


# =============================================================================
# CLI
# =============================================================================

def str2bool(value: Any) -> bool:
    """Parse command-line booleans."""
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "y", "t"}:
        return True
    if lowered in {"0", "false", "no", "n", "f"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got {value!r}")


def build_parser() -> argparse.ArgumentParser:
    """Build command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Strict V6 Stage-1 SPRD: Gold + K-sampled Evidence + Single Teacher"
    )
    parser.add_argument("--dataset_path", required=True, help="Input .json or .jsonl")
    parser.add_argument("--output_path", default=None, help="Output .json or .jsonl; required unless validating only")
    parser.add_argument("--schema_path", default=None, help="Simple JSON schema containing entity_types and relation_types")
    parser.add_argument("--validate_only", type=str2bool, nargs="?", const=True, default=False)

    parser.add_argument("--api_key", default=None, help="Alternatively set TEACHER_API_KEY or API_KEY")
    parser.add_argument("--base_url", default="https://api.openai.com/v1")
    parser.add_argument("--model", default=None, help="Teacher model; required unless validating only")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--temperature_jitter", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=1800)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max_retries", type=int, default=3)

    parser.add_argument("--evidence_k", type=int, default=3)
    parser.add_argument("--min_ner_score", type=float, default=0.85)
    parser.add_argument("--min_re_score", type=float, default=0.85)
    parser.add_argument("--task_mode", choices=["both", "ner", "re"], default="both")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--max_samples", type=int, default=None, help="Optional first-N limit for smoke testing")
    parser.add_argument("--resume", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--retry_rejected_on_resume", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--save_all_candidates", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    schema = load_schema(args.schema_path)
    raw = load_data(args.dataset_path)
    if args.max_samples is not None:
        raw = raw[:args.max_samples]
    _, report = validate_dataset(raw, schema)
    if args.validate_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(0 if not report["invalid_samples"] and not report["errors"] else 2)

    if report["invalid_samples"] or report["errors"]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise ValueError("Dataset validation failed before API invocation")
    if not args.output_path:
        raise ValueError("--output_path is required unless --validate_only true")
    if not args.model:
        raise ValueError("--model is required unless --validate_only true")

    api_key = args.api_key or os.environ.get("TEACHER_API_KEY") or os.environ.get("API_KEY")
    if not api_key:
        raise ValueError("Provide --api_key or set TEACHER_API_KEY/API_KEY")

    client = TeacherClient(TeacherConfig(
        model=args.model,
        api_key=api_key,
        base_url=args.base_url,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_retries=args.max_retries,
    ))
    augment_dataset(
        dataset_path=args.dataset_path,
        output_path=args.output_path,
        client=client,
        schema=schema,
        evidence_k=args.evidence_k,
        task_mode=args.task_mode,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        resume=args.resume,
        retry_rejected_on_resume=args.retry_rejected_on_resume,
        min_ner_score=args.min_ner_score,
        min_re_score=args.min_re_score,
        temperature_jitter=args.temperature_jitter,
        seed=args.seed,
        save_all_candidates=args.save_all_candidates,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
