"""Module C: Schema-aware Knowledge Purification for Multi-teacher Distillation.

SPRD v2 purification policy for MGBIE-style agricultural IE:
1. Text locatability is a hard constraint for teacher-generated candidates.
2. Entity labels and relation labels are hard constraints.
3. head_type-relation-tail_type combinations are frequency-aware priors
   (core / observed / rare / prior / label_only / unseen), not absolute laws.
4. Gold annotations are always preserved; schema priors never delete gold.
5. Teacher-only unseen/invalid relation candidates become Module D hard negatives
   instead of being silently mixed into positive supervision.

This file is intended to pair with schema_v2.py and augment_sprd_v2.py.
"""

from __future__ import annotations

import re
import logging
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter

logger = logging.getLogger(__name__)

# Import from centralized schema module.  The try/except keeps the file usable
# with the older schema.py during transition, although schema_v2.py is preferred.
try:
    from schema import (
        DEFAULT_RELATION_CONSTRAINTS,
        DEFAULT_ENTITY_TYPES,
        DEFAULT_RELATION_TYPES,
        is_schema_valid,
        is_locatable,
        schema_score,
        get_legacy_constraints,
        get_schema_status,
        classify_negative,
        entity_type_score,
        is_entity_type_valid,
        is_relation_type_valid,
    )
except ImportError:  # pragma: no cover - compatibility with legacy schema.py
    from schema import (  # type: ignore
        DEFAULT_RELATION_CONSTRAINTS,
        DEFAULT_ENTITY_TYPES,
        DEFAULT_RELATION_TYPES,
        is_schema_valid,
        is_locatable,
        schema_score,
        get_legacy_constraints,
    )

    def get_schema_status(head_type: str, relation: str, tail_type: str, schema: dict = None) -> str:  # type: ignore
        if relation not in (schema or {}).get("relation_types", DEFAULT_RELATION_TYPES):
            return "invalid_relation"
        return "prior" if is_schema_valid(head_type, relation, tail_type, schema) else "unseen"

    def classify_negative(head_type: str, relation: str, tail_type: str, text: str = None, schema: dict = None) -> str:  # type: ignore
        return "schema_valid_unsupported" if is_schema_valid(head_type, relation, tail_type, schema) else "schema_unseen"

    def entity_type_score(entity_type: str, entity_text: str, text: str = None, schema: dict = None) -> float:  # type: ignore
        return 1.0 if entity_type in (schema or {}).get("entity_types", DEFAULT_ENTITY_TYPES) else 0.0

    def is_entity_type_valid(entity_type: str, schema: dict) -> bool:  # type: ignore
        return entity_type in schema.get("entity_types", DEFAULT_ENTITY_TYPES)

    def is_relation_type_valid(relation: str, schema: dict) -> bool:  # type: ignore
        return relation in schema.get("relation_types", DEFAULT_RELATION_TYPES)


# ============================================================
# Normalization and key helpers
# ============================================================

def _normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _normalize_label(label: Any) -> str:
    return str(label or "").strip().upper()


def _entity_key(entity: Dict[str, Any]) -> Tuple[str, str]:
    return (_normalize_text(entity.get("text", "")), _normalize_label(entity.get("label", "")))


def _relation_key(rel: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    return (
        _normalize_text(rel.get("head", "")),
        _normalize_label(rel.get("head_type", "")),
        _normalize_label(rel.get("label", "")),
        _normalize_text(rel.get("tail", "")),
        _normalize_label(rel.get("tail_type", "")),
    )


def _relation_pair_key(rel: Dict[str, Any]) -> Tuple[str, str]:
    return (_normalize_text(rel.get("head", "")), _normalize_text(rel.get("tail", "")))


def _build_schema(
    schema: Optional[dict] = None,
    relation_constraints: Optional[dict] = None,
) -> dict:
    """Build a schema object that works with schema_v2 and legacy callers."""
    if schema:
        return schema
    return {
        "entity_types": set(DEFAULT_ENTITY_TYPES),
        "relation_types": set(DEFAULT_RELATION_TYPES),
        "relation_constraints": relation_constraints or DEFAULT_RELATION_CONSTRAINTS,
    }


def _schema_status(rel: Dict[str, Any], schema: dict) -> str:
    return get_schema_status(
        rel.get("head_type", ""),
        rel.get("label", ""),
        rel.get("tail_type", ""),
        schema,
    )


def _is_positive_schema_status(status: str) -> bool:
    return str(status or "").lower() in {"core", "observed", "rare", "prior", "label_only"}


def _is_hard_invalid_schema_status(status: str) -> bool:
    return str(status or "").lower() in {"invalid_entity", "invalid_relation"}


def _negative_type_from_status(status: str) -> str:
    status = str(status or "").lower()
    if status in {"invalid_entity", "invalid_relation"}:
        return "schema_invalid_label"
    if status == "unseen":
        return "schema_unseen"
    if status == "rare":
        return "rare_schema_valid"
    if status in {"core", "observed", "prior", "label_only"}:
        return "schema_valid_unsupported"
    return "schema_unknown"


def _annotate_relation_schema(rel: Dict[str, Any], text: str, schema: dict) -> Dict[str, Any]:
    item = dict(rel)
    status = _schema_status(item, schema)
    item["_schema_status"] = status
    item["schema_status"] = status
    try:
        item["_schema_score"] = schema_score(
            item.get("head_type", ""),
            item.get("label", ""),
            item.get("tail_type", ""),
            text,
            schema,
        )
    except Exception:
        item["_schema_score"] = 0.0
    return item


# ============================================================
# Layer 1: Text Locatability
# ============================================================

def check_text_locatability(entity_text: str, original_text: str) -> bool:
    """Check if entity is a continuous span in the original text."""
    return is_locatable(entity_text, original_text)


def check_evidence_locatability(evidence: str, original_text: str) -> bool:
    """Check if evidence span can be found in original text."""
    if not evidence or str(evidence).strip().lower() in {"not found", "not supported", "none", "null"}:
        return False
    return _normalize_text(evidence) in _normalize_text(original_text)


def purify_locatability(
    entities: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
    original_text: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Layer 1: keep teacher candidates whose spans are locatable in text."""
    purified_entities: List[Dict[str, Any]] = []
    for e in entities or []:
        if check_text_locatability(e.get("text", ""), original_text):
            purified_entities.append(e)
        else:
            logger.debug("Locatability filter: entity %r not found", e.get("text", ""))

    purified_relations: List[Dict[str, Any]] = []
    for r in relations or []:
        head_ok = check_text_locatability(r.get("head", ""), original_text)
        tail_ok = check_text_locatability(r.get("tail", ""), original_text)
        if head_ok and tail_ok:
            purified_relations.append(r)
        else:
            logger.debug(
                "Locatability filter: relation (%r, %r) not locatable",
                r.get("head", ""),
                r.get("tail", ""),
            )

    return purified_entities, purified_relations


# ============================================================
# Layer 2: Schema status, not hard combination filtering
# ============================================================

def check_schema_validity(
    head_type: str,
    relation: str,
    tail_type: str,
    relation_constraints: dict = None,
    schema: dict = None,
) -> bool:
    """Backward-compatible validity check.

    Under SPRD v2, this means labels are legal and the relation pattern has a
    positive prior status.  Use get_schema_status() for finer decisions.
    """
    schema_obj = _build_schema(schema, relation_constraints)
    return _is_positive_schema_status(get_schema_status(head_type, relation, tail_type, schema_obj))


def purify_schema(
    relations: List[Dict[str, Any]],
    relation_constraints: dict = None,
    schema: dict = None,
    text: str = "",
    keep_rare: bool = True,
) -> List[Dict[str, Any]]:
    """Layer 2: keep positive-prior relations and attach schema metadata.

    This no longer treats all non-listed combinations as hard violations in the
    way the old allowed_patterns design did.  rare/observed/core are kept;
    unseen or invalid labels are excluded from positive teacher additions.
    """
    schema_obj = _build_schema(schema, relation_constraints)
    purified: List[Dict[str, Any]] = []
    for r in relations or []:
        item = _annotate_relation_schema(r, text, schema_obj)
        status = item.get("_schema_status", "unseen")
        if _is_positive_schema_status(status) and (keep_rare or status != "rare"):
            purified.append(item)
        else:
            logger.debug(
                "Schema prior filter: %s-%s-%s has status=%s",
                r.get("head_type"), r.get("label"), r.get("tail_type"), status,
            )
    return purified


# ============================================================
# Parsing helpers
# ============================================================

def _strip_code_fences(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"^\s*```(?:\w+)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def _split_blocks(text: str, start_tag: str) -> List[str]:
    """Split text into blocks at each occurrence of start_tag."""
    text = _strip_code_fences(text)
    pattern = rf"(?={re.escape(start_tag)})"
    return [b.strip() for b in re.split(pattern, text) if b.strip()]


def _extract_field(block: str, tag: str) -> str:
    """Extract the value of [TAG] from a block."""
    m = re.search(re.escape(f"[{tag}]") + r"\s*(.*?)(?=\n\[|$)", block, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _parse_typed_span(text: str) -> Tuple[str, str]:
    """Parse 'span ([TYPE] TYPE)' into (span, TYPE)."""
    text = str(text or "").strip()
    m = re.match(r"(.*?)\s*\(\s*\[TYPE\]\s*(.*?)\s*\)\s*$", text, re.IGNORECASE)
    if m:
        return m.group(1).strip(), _normalize_label(m.group(2))
    m2 = re.match(r"\[TYPE\]\s*(.*)", text, re.IGNORECASE)
    if m2:
        return "", _normalize_label(m2.group(1))
    return text, ""


def parse_evidence_entities(evidence_text: str) -> List[Dict[str, Any]]:
    """Parse entities from Module A or discovery evidence text.

    Supports:
    - structured format with [ENTITY] / [TYPE]
    - compact candidate format [E] text [T] type
    - [NO_ENTITY] empty outputs
    """
    evidence_text = _strip_code_fences(evidence_text)
    if not evidence_text or "[NO_ENTITY]" in evidence_text.upper():
        return []

    entities: List[Dict[str, Any]] = []

    for block in _split_blocks(evidence_text, "[ENTITY]"):
        ent_text = _extract_field(block, "ENTITY")
        ent_type = _normalize_label(_extract_field(block, "TYPE"))
        if not ent_text or not ent_type:
            continue
        entities.append({
            "text": ent_text,
            "label": ent_type,
            "evidence_span": _extract_field(block, "EVIDENCE_SPAN") or ent_text,
            "context_trigger": _extract_field(block, "CONTEXT_TRIGGER") or "",
            "boundary_reason": _extract_field(block, "BOUNDARY_REASON") or "",
            "schema_note": _extract_field(block, "SCHEMA_NOTE") or "",
            "confidence": _extract_field(block, "CONFIDENCE") or "",
        })

    if not entities:
        pattern = r"\[E\]\s*(.*?)\s*\[T\]\s*(.*?)(?=\s*\[E\]|$)"
        for m in re.finditer(pattern, evidence_text, flags=re.DOTALL | re.IGNORECASE):
            ent_text = m.group(1).strip()
            ent_type = _normalize_label(m.group(2).strip())
            if ent_text and ent_type:
                entities.append({"text": ent_text, "label": ent_type})

    return entities


def parse_evidence_relations(evidence_text: str) -> List[Dict[str, Any]]:
    """Parse relations from Module A or discovery evidence text.

    Supports:
    - structured format with [HEAD] / [RELATION] / [TAIL]
    - compact candidate format [H] ... [T] ... [R] ... [O] ... [T] ...
    - [NO_RELATION] empty outputs
    """
    evidence_text = _strip_code_fences(evidence_text)
    if not evidence_text or "[NO_RELATION]" in evidence_text.upper():
        return []

    relations: List[Dict[str, Any]] = []

    for block in _split_blocks(evidence_text, "[HEAD]"):
        head_line = _extract_field(block, "HEAD")
        tail_line = _extract_field(block, "TAIL")
        rel = _normalize_label(_extract_field(block, "RELATION"))
        if not head_line or not tail_line or not rel:
            continue

        head, head_type = _parse_typed_span(head_line)
        tail, tail_type = _parse_typed_span(tail_line)
        if not head or not tail:
            continue

        relations.append({
            "head": head,
            "head_type": head_type,
            "label": rel,
            "tail": tail,
            "tail_type": tail_type,
            "evidence": _extract_field(block, "EVIDENCE_SENTENCE") or _extract_field(block, "EVIDENCE") or "",
            "trigger": _extract_field(block, "TRIGGER") or "",
            "schema_note": _extract_field(block, "SCHEMA") or "",
            "schema_status": _extract_field(block, "SCHEMA_STATUS") or "",
            "head_role": _extract_field(block, "HEAD_ROLE") or "",
            "tail_role": _extract_field(block, "TAIL_ROLE") or "",
            "confidence": _extract_field(block, "CONFIDENCE") or "",
        })

    if not relations:
        pattern = r"\[H\]\s*(.*?)\s*\[T\]\s*(.*?)\s*\[R\]\s*(.*?)\s*\[O\]\s*(.*?)\s*\[T\]\s*(.*?)(?=\s*\[H\]|$)"
        for m in re.finditer(pattern, evidence_text, flags=re.DOTALL | re.IGNORECASE):
            head = m.group(1).strip()
            head_type = _normalize_label(m.group(2).strip())
            rel = _normalize_label(m.group(3).strip())
            tail = m.group(4).strip()
            tail_type = _normalize_label(m.group(5).strip())
            if head and rel and tail:
                relations.append({
                    "head": head,
                    "head_type": head_type,
                    "label": rel,
                    "tail": tail,
                    "tail_type": tail_type,
                })

    return relations


# ============================================================
# Layer 3: Multi-teacher agreement
# ============================================================

def compute_entity_agreement(
    teacher_entities: List[List[Dict[str, Any]]],
    min_votes: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Compute entity agreement across teachers."""
    if not teacher_entities:
        return []

    entity_votes: Counter = Counter()
    entity_examples: Dict[Tuple[str, str], Dict[str, Any]] = {}
    entity_teachers: Dict[Tuple[str, str], List[str]] = {}

    for idx, teacher_ents in enumerate(teacher_entities):
        seen = set()
        for e in teacher_ents or []:
            key = _entity_key(e)
            if not key[0] or not key[1] or key in seen:
                continue
            entity_votes[key] += 1
            entity_examples.setdefault(key, e)
            entity_teachers.setdefault(key, []).append(f"teacher_{idx}")
            seen.add(key)

    threshold = min_votes or (len(teacher_entities) // 2 + 1)
    agreed: List[Dict[str, Any]] = []
    for key, count in entity_votes.items():
        if count >= threshold:
            item = dict(entity_examples[key])
            item["_vote_count"] = count
            item["_agreement_ratio"] = count / max(len(teacher_entities), 1)
            agreed.append(item)
    return agreed


def compute_relation_agreement(
    teacher_relations: List[List[Dict[str, Any]]],
    min_votes: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Compute relation agreement across teachers."""
    if not teacher_relations:
        return []

    relation_votes: Counter = Counter()
    relation_examples: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}

    for teacher_rels in teacher_relations:
        seen = set()
        for r in teacher_rels or []:
            key = _relation_key(r)
            if not key[0] or not key[2] or not key[3] or key in seen:
                continue
            relation_votes[key] += 1
            relation_examples.setdefault(key, r)
            seen.add(key)

    threshold = min_votes or (len(teacher_relations) // 2 + 1)
    agreed: List[Dict[str, Any]] = []
    for key, count in relation_votes.items():
        if count >= threshold:
            item = dict(relation_examples[key])
            item["_vote_count"] = count
            item["_agreement_ratio"] = count / max(len(teacher_relations), 1)
            agreed.append(item)
    return agreed


def purify_multi_teacher_agreement(
    multi_teacher_evidence: List[str],
    task_type: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Layer 3: keep candidates with majority agreement."""
    if not multi_teacher_evidence:
        return [], []
    if task_type == "ner":
        all_entities = [parse_evidence_entities(ev) for ev in multi_teacher_evidence]
        return compute_entity_agreement(all_entities), []
    all_relations = [parse_evidence_relations(ev) for ev in multi_teacher_evidence]
    return [], compute_relation_agreement(all_relations)


# ============================================================
# Layer 4: Gold consistency
# ============================================================

def purify_gold_consistency(
    entities: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
    gold_entities: List[Dict[str, Any]],
    gold_relations: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Preserve gold and remove teacher additions that conflict with gold."""
    gold_entities = gold_entities or []
    gold_relations = gold_relations or []

    gold_ent_keys = {_entity_key(e) for e in gold_entities}
    gold_ent_texts = {_normalize_text(e.get("text", "")) for e in gold_entities}

    gold_rel_keys = {_relation_key(r) for r in gold_relations}
    gold_rel_pairs = {_relation_pair_key(r) for r in gold_relations}

    purified_entities = [dict(e) for e in gold_entities]
    seen_entities = set(gold_ent_keys)
    for e in entities or []:
        key = _entity_key(e)
        if key in seen_entities:
            continue
        if key[0] in gold_ent_texts:
            continue
        purified_entities.append(e)
        seen_entities.add(key)

    purified_relations = [dict(r) for r in gold_relations]
    seen_relations = set(gold_rel_keys)
    for r in relations or []:
        key = _relation_key(r)
        if key in seen_relations:
            continue
        if _relation_pair_key(r) in gold_rel_pairs:
            continue
        purified_relations.append(r)
        seen_relations.add(key)

    return purified_entities, purified_relations


# ============================================================
# Full legacy-style purification pipeline
# ============================================================

def purify_multi_teacher_output(
    multi_teacher_evidence: List[str],
    original_text: str,
    task_type: str,
    gold_entities: Optional[List[Dict[str, Any]]] = None,
    gold_relations: Optional[List[Dict[str, Any]]] = None,
    teacher_names: Optional[List[str]] = None,
    use_router: bool = True,
    relation_constraints: dict = None,
    schema: dict = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Backward-compatible four-layer purification pipeline."""
    schema_obj = _build_schema(schema, relation_constraints)
    gold_ents = gold_entities or []
    gold_rels = gold_relations or []

    if use_router and len(multi_teacher_evidence) > 1:
        names = teacher_names or [f"teacher_{i}" for i in range(len(multi_teacher_evidence))]
        router = SimpleTeacherRouter(names)
        best_idx = router.select_best_teacher(
            multi_teacher_evidence,
            task_type,
            original_text,
            gold_entities=gold_ents,
            gold_relations=gold_rels,
            schema=schema_obj,
        )
        agreed_entities, agreed_relations = purify_multi_teacher_agreement([multi_teacher_evidence[best_idx]], task_type)
        if not agreed_entities and not agreed_relations:
            agreed_entities, agreed_relations = purify_multi_teacher_agreement(multi_teacher_evidence, task_type)
    else:
        agreed_entities, agreed_relations = purify_multi_teacher_agreement(multi_teacher_evidence, task_type)

    locatable_entities, locatable_relations = purify_locatability(agreed_entities, agreed_relations, original_text)
    schema_valid_relations = purify_schema(locatable_relations, schema=schema_obj, text=original_text)
    final_entities, final_relations = purify_gold_consistency(
        locatable_entities,
        schema_valid_relations,
        gold_ents,
        gold_rels,
    )

    logger.debug(
        "Purification: %d teachers -> %d agreed -> %d locatable -> %d schema-positive -> %d final",
        len(multi_teacher_evidence),
        len(agreed_entities) + len(agreed_relations),
        len(locatable_entities) + len(locatable_relations),
        len(schema_valid_relations),
        len(final_entities) + len(final_relations),
    )

    return final_entities, final_relations


# ============================================================
# Router-based teacher selection
# ============================================================

class SimpleTeacherRouter:
    """Heuristic router for selecting best teacher evidence per sample."""

    def __init__(self, teacher_names: List[str]):
        self.teacher_names = teacher_names
        self.teacher_scores = {name: 0.0 for name in teacher_names}
        self.teacher_counts = {name: 0 for name in teacher_names}

    def select_best_teacher(
        self,
        multi_teacher_evidence: List[str],
        task_type: str,
        original_text: str,
        gold_entities: Optional[List[Dict[str, Any]]] = None,
        gold_relations: Optional[List[Dict[str, Any]]] = None,
        relation_constraints: dict = None,
        schema: dict = None,
    ) -> int:
        if len(multi_teacher_evidence) <= 1:
            return 0
        schema_obj = _build_schema(schema, relation_constraints)
        scores: List[float] = []

        for evidence in multi_teacher_evidence:
            score = 0.0
            if task_type == "ner":
                ents = parse_evidence_entities(evidence)
                locatable = sum(1 for e in ents if check_text_locatability(e.get("text", ""), original_text))
                score += locatable / max(len(ents), 1) * 0.35
                if ents:
                    valid_labels = sum(1 for e in ents if is_entity_type_valid(_normalize_label(e.get("label", "")), schema_obj))
                    score += valid_labels / max(len(ents), 1) * 0.20
                if gold_entities:
                    gold_keys = {_entity_key(e) for e in gold_entities}
                    matches = sum(1 for e in ents if _entity_key(e) in gold_keys)
                    score += matches / max(len(gold_entities), 1) * 0.45
            else:
                rels = parse_evidence_relations(evidence)
                locatable = sum(
                    1 for r in rels
                    if check_text_locatability(r.get("head", ""), original_text)
                    and check_text_locatability(r.get("tail", ""), original_text)
                )
                score += locatable / max(len(rels), 1) * 0.25

                if rels:
                    rel_schema_scores = [
                        schema_score(
                            r.get("head_type", ""),
                            r.get("label", ""),
                            r.get("tail_type", ""),
                            original_text,
                            schema_obj,
                        )
                        for r in rels
                    ]
                    score += (sum(rel_schema_scores) / max(len(rel_schema_scores), 1)) * 0.30

                if gold_relations:
                    gold_keys = {_relation_key(r) for r in gold_relations}
                    matches = sum(1 for r in rels if _relation_key(r) in gold_keys)
                    score += matches / max(len(gold_relations), 1) * 0.45
            scores.append(score)

        return scores.index(max(scores)) if scores else 0

    def update_scores(self, teacher_idx: int, reward: float):
        name = self.teacher_names[teacher_idx]
        self.teacher_scores[name] += reward
        self.teacher_counts[name] += 1


# ============================================================
# Evidence builders
# ============================================================

def _build_purified_evidence_ner(
    agreed_entities: List[Dict[str, Any]],
    teacher_names: List[str],
) -> str:
    parts: List[str] = []
    for e in agreed_entities or []:
        teachers = e.get("_teachers", teacher_names)
        teacher_str = ",".join(teachers) if isinstance(teachers, list) else str(teachers)
        evidence_span = e.get("evidence_span", e.get("text", ""))
        context_trigger = e.get("context_trigger", "")
        boundary_reason = e.get("boundary_reason", "")
        schema_note = e.get("schema_note", f"{e.get('label', '')} type entity")

        block = (
            f"[ENTITY] {e.get('text', '')}\n"
            f"[TYPE] {_normalize_label(e.get('label', ''))}\n"
            f"[EVIDENCE_SPAN] {evidence_span}\n"
        )
        if context_trigger:
            block += f"[CONTEXT_TRIGGER] {context_trigger}\n"
        if boundary_reason:
            block += f"[BOUNDARY_REASON] {boundary_reason}\n"
        block += f"[SCHEMA_NOTE] {schema_note}\n"
        block += f"[TEACHER_AGREEMENT] {teacher_str}"
        parts.append(block)
    return "\n\n".join(parts)


def _build_purified_evidence_re(
    agreed_relations: List[Dict[str, Any]],
    teacher_names: List[str],
) -> str:
    parts: List[str] = []
    for r in agreed_relations or []:
        teachers = r.get("_teachers", teacher_names)
        teacher_str = ",".join(teachers) if isinstance(teachers, list) else str(teachers)
        evidence = r.get("evidence", f"{r.get('head', '')} ... {r.get('tail', '')}")
        trigger = r.get("trigger", r.get("label", ""))
        head_role = r.get("head_role", "subject")
        tail_role = r.get("tail_role", "object")
        status = r.get("schema_status") or r.get("_schema_status") or "unknown"
        schema_note = r.get(
            "schema_note",
            f"{r.get('head_type', '')}-{r.get('label', '')}-{r.get('tail_type', '')}; schema_status={status}",
        )
        if "schema_status" not in schema_note.lower() and status != "unknown":
            schema_note = f"{schema_note}; schema_status={status}"

        block = (
            f"[HEAD] {r.get('head', '')} ([TYPE] {_normalize_label(r.get('head_type', ''))})\n"
            f"[RELATION] {_normalize_label(r.get('label', ''))}\n"
            f"[TAIL] {r.get('tail', '')} ([TYPE] {_normalize_label(r.get('tail_type', ''))})\n"
            f"[EVIDENCE_SENTENCE] {evidence}\n"
            f"[TRIGGER] {trigger}\n"
            f"[SCHEMA] {schema_note}\n"
            f"[HEAD_ROLE] {head_role}\n"
            f"[TAIL_ROLE] {tail_role}\n"
            f"[TEACHER_AGREEMENT] {teacher_str}"
        )
        parts.append(block)
    return "\n\n".join(parts)


# ============================================================
# Contrastive candidate helpers
# ============================================================

def _best_gold_relation_for_negative(
    gold_relations: List[Dict[str, Any]],
    negative: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not gold_relations:
        return None
    # Prefer same entity pair, then same head, then first gold.
    neg_pair = _relation_pair_key(negative)
    for rel in gold_relations:
        if _relation_pair_key(rel) == neg_pair:
            return dict(rel)
    neg_head = _normalize_text(negative.get("head", ""))
    for rel in gold_relations:
        if _normalize_text(rel.get("head", "")) == neg_head:
            return dict(rel)
    return dict(gold_relations[0])


def _best_gold_entity_for_negative(
    gold_entities: List[Dict[str, Any]],
    negative: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not gold_entities:
        return None
    neg_text = _normalize_text(negative.get("text", ""))
    for ent in gold_entities:
        if _normalize_text(ent.get("text", "")) == neg_text:
            return dict(ent)
    return dict(gold_entities[0])


def _find_teacher_conflicts(
    teacher_parsed: List[List[Dict[str, Any]]],
    task_type: str,
    teacher_names: List[str],
    schema: Optional[dict] = None,
    text: str = "",
) -> List[Dict[str, Any]]:
    """Find teacher disagreements for candidate-level contrastive learning."""
    conflicts: List[Dict[str, Any]] = []
    schema_obj = _build_schema(schema)

    if task_type == "ner":
        span_teacher_labels: Dict[str, Dict[str, str]] = {}
        for teacher_name, entities in zip(teacher_names, teacher_parsed):
            for e in entities or []:
                if not is_entity_type_valid(_normalize_label(e.get("label", "")), schema_obj):
                    continue
                key = _normalize_text(e.get("text", ""))
                if not key:
                    continue
                span_teacher_labels.setdefault(key, {})[teacher_name] = _normalize_label(e.get("label", ""))

        for span, labels_by_teacher in span_teacher_labels.items():
            unique_labels = set(labels_by_teacher.values())
            if len(unique_labels) <= 1:
                continue
            label_counts = Counter(labels_by_teacher.values())
            pos_label = label_counts.most_common(1)[0][0]
            neg_label = label_counts.most_common()[-1][0]
            conflicts.append({
                "span": span,
                "positive": {"text": span, "label": pos_label},
                "negative": {"text": span, "label": neg_label, "negative_type": "wrong_type"},
                "source": "teacher_conflict",
                "teacher_labels": labels_by_teacher,
                "pos_teachers": [t for t, lab in labels_by_teacher.items() if lab == pos_label],
            })
        return conflicts

    pair_teacher_rels: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for teacher_name, relations in zip(teacher_names, teacher_parsed):
        for r in relations or []:
            if not r.get("head") or not r.get("tail"):
                continue
            item = _annotate_relation_schema(r, text, schema_obj)
            key = _relation_pair_key(item)
            pair_teacher_rels.setdefault(key, {})[teacher_name] = item

    for pair, rels_by_teacher in pair_teacher_rels.items():
        unique_rels = set(_normalize_label(r.get("label", "")) for r in rels_by_teacher.values())
        if len(unique_rels) <= 1:
            continue
        rel_counts = Counter(_normalize_label(r.get("label", "")) for r in rels_by_teacher.values())
        pos_rel = rel_counts.most_common(1)[0][0]
        neg_rel = rel_counts.most_common()[-1][0]
        pos_example = next((dict(r) for r in rels_by_teacher.values() if _normalize_label(r.get("label", "")) == pos_rel), None)
        neg_example = next((dict(r) for r in rels_by_teacher.values() if _normalize_label(r.get("label", "")) == neg_rel), None)
        if pos_example and neg_example:
            neg_status = neg_example.get("_schema_status") or _schema_status(neg_example, schema_obj)
            neg_example["negative_type"] = _negative_type_from_status(neg_status) if neg_status == "unseen" else "wrong_relation"
            conflicts.append({
                "pair": pair,
                "positive": pos_example,
                "negative": neg_example,
                "source": "teacher_conflict",
                "teacher_labels": {t: _normalize_label(r.get("label", "")) for t, r in rels_by_teacher.items()},
                "negative_schema_status": neg_status,
            })

    return conflicts


# ============================================================
# Gold evidence alignment
# ============================================================

def _align_teacher_entities_to_gold(
    gold_entities: List[Dict[str, Any]],
    all_teacher_entities: List[List[Dict[str, Any]]],
    teacher_names: List[str],
) -> List[Dict[str, Any]]:
    """Align teacher evidence fields to gold entities."""
    aligned: List[Dict[str, Any]] = []
    for gold in gold_entities or []:
        matches: List[Dict[str, Any]] = []
        gold_key = _entity_key(gold)
        for ti, ents in enumerate(all_teacher_entities):
            for e in ents or []:
                if _entity_key(e) == gold_key:
                    item = dict(gold)
                    item.update({
                        "evidence_span": e.get("evidence_span", gold.get("text", "")),
                        "context_trigger": e.get("context_trigger", ""),
                        "boundary_reason": e.get("boundary_reason", ""),
                        "schema_note": e.get("schema_note", f"{gold.get('label', '')} type entity"),
                        "confidence": e.get("confidence", ""),
                        "_teacher": teacher_names[ti],
                    })
                    matches.append(item)
        if matches:
            best = max(
                matches,
                key=lambda x: sum(bool(x.get(k)) for k in ["evidence_span", "context_trigger", "boundary_reason", "schema_note"]),
            )
            best["_teachers"] = [m["_teacher"] for m in matches]
            aligned.append(best)
        else:
            item = dict(gold)
            item.update({
                "evidence_span": gold.get("text", ""),
                "context_trigger": "",
                "boundary_reason": "",
                "schema_note": f"{gold.get('label', '')} type entity",
                "_teachers": [],
            })
            aligned.append(item)
    return aligned


def _align_teacher_relations_to_gold(
    gold_relations: List[Dict[str, Any]],
    all_teacher_relations: List[List[Dict[str, Any]]],
    teacher_names: List[str],
    text: str = "",
    schema: Optional[dict] = None,
) -> List[Dict[str, Any]]:
    """Align teacher evidence fields to gold relations.

    Gold decides what relation is supervised.  Teacher output supplies the
    evidence fields where possible.  Schema status is metadata only and never
    removes a gold relation.
    """
    schema_obj = _build_schema(schema)
    aligned: List[Dict[str, Any]] = []
    for gold in gold_relations or []:
        matches: List[Dict[str, Any]] = []
        gold_key = _relation_key(gold)
        for ti, rels in enumerate(all_teacher_relations):
            for r in rels or []:
                if _relation_key(r) == gold_key:
                    item = _annotate_relation_schema(dict(gold), text, schema_obj)
                    item.update({
                        "evidence": r.get("evidence", ""),
                        "trigger": r.get("trigger", ""),
                        "schema_note": r.get("schema_note", ""),
                        "head_role": r.get("head_role", "subject"),
                        "tail_role": r.get("tail_role", "object"),
                        "confidence": r.get("confidence", ""),
                        "_teacher": teacher_names[ti],
                    })
                    matches.append(item)
        if matches:
            best = max(
                matches,
                key=lambda x: sum(bool(x.get(k)) for k in ["evidence", "trigger", "schema_note", "head_role", "tail_role"]),
            )
            best["_teachers"] = [m["_teacher"] for m in matches]
            aligned.append(best)
        else:
            item = _annotate_relation_schema(dict(gold), text, schema_obj)
            item.update({
                "evidence": f"{gold.get('head', '')} ... {gold.get('tail', '')}",
                "trigger": gold.get("label", ""),
                "schema_note": (
                    f"{gold.get('head_type', '')}-{gold.get('label', '')}-{gold.get('tail_type', '')}; "
                    f"schema_status={item.get('_schema_status', 'unknown')}"
                ),
                "head_role": "subject",
                "tail_role": "object",
                "_teachers": [],
            })
            aligned.append(item)
    return aligned


# ============================================================
# Main multi-teacher IE purification API
# ============================================================

def purify_teacher_outputs(
    teacher_outputs: List[Dict[str, Any]],
    gold_entities: List[Dict[str, Any]],
    gold_relations: List[Dict[str, Any]],
    text: str,
    task_type: str,
    relation_constraints: dict = None,
    schema: dict = None,
) -> Dict[str, Any]:
    """Multi-teacher IE purification with frequency-aware schema priors.

    Returns:
      purified_evidence, purified_entities, purified_relations, verify_examples,
      contrastive_candidates, schema_negative_candidates, report.
    """
    schema_obj = _build_schema(schema, relation_constraints)
    teacher_outputs = teacher_outputs or []
    gold_entities = gold_entities or []
    gold_relations = gold_relations or []

    teacher_names = [t.get("teacher", f"teacher_{i}") for i, t in enumerate(teacher_outputs)]
    all_parsed_entities = [t.get("parsed_entities", []) or [] for t in teacher_outputs]
    all_parsed_relations = [t.get("parsed_relations", []) or [] for t in teacher_outputs]

    loc_removed = 0
    invalid_entity_label_removed = 0
    invalid_relation_label_removed = 0
    schema_unseen_count = 0
    schema_status_counts: Counter = Counter()

    # Layer 1 + label validation for NER candidates.
    grouped_ents: List[List[Dict[str, Any]]] = []
    for teacher_ents in all_parsed_entities:
        locatable: List[Dict[str, Any]] = []
        for e in teacher_ents:
            label = _normalize_label(e.get("label", ""))
            if not check_text_locatability(e.get("text", ""), text):
                loc_removed += 1
                continue
            if not is_entity_type_valid(label, schema_obj):
                invalid_entity_label_removed += 1
                continue
            item = dict(e)
            item["label"] = label
            item["_score"] = entity_type_score(label, item.get("text", ""), text, schema_obj)
            locatable.append(item)
        grouped_ents.append(locatable)

    # Layer 1 + schema status for RE candidates.
    grouped_rels_positive: List[List[Dict[str, Any]]] = []
    schema_negative_candidates: List[Dict[str, Any]] = []
    for teacher_rels in all_parsed_relations:
        positive_rels: List[Dict[str, Any]] = []
        for r in teacher_rels:
            if not check_text_locatability(r.get("head", ""), text) or not check_text_locatability(r.get("tail", ""), text):
                loc_removed += 1
                continue
            item = _annotate_relation_schema(r, text, schema_obj)
            status = item.get("_schema_status", "unseen")
            schema_status_counts[status] += 1
            if status == "invalid_relation":
                invalid_relation_label_removed += 1
            if _is_positive_schema_status(status):
                positive_rels.append(item)
            else:
                if status == "unseen":
                    schema_unseen_count += 1
                neg = {
                    "head": item.get("head", ""),
                    "head_type": item.get("head_type", ""),
                    "label": item.get("label", ""),
                    "tail": item.get("tail", ""),
                    "tail_type": item.get("tail_type", ""),
                    "negative_type": _negative_type_from_status(status),
                    "schema_status": status,
                    "schema_score": item.get("_schema_score", 0.0),
                    "source": "purification_schema_status",
                }
                schema_negative_candidates.append(neg)
        grouped_rels_positive.append(positive_rels)

    # Layer 3: teacher agreement.  Keep majority candidates as positive additions.
    if task_type == "ner":
        agreed_entities = compute_entity_agreement(grouped_ents)
        agreed_relations: List[Dict[str, Any]] = []
    else:
        agreed_relations = compute_relation_agreement(grouped_rels_positive)
        agreed_entities = []

    # Add teacher names and composite scores.
    for e in agreed_entities:
        matching_teachers: List[str] = []
        for i, teacher_ents in enumerate(grouped_ents):
            if any(_entity_key(te) == _entity_key(e) for te in teacher_ents):
                matching_teachers.append(teacher_names[i])
        e["_teachers"] = matching_teachers
        agreement_ratio = len(matching_teachers) / max(len(teacher_outputs), 1)
        e["_agreement_ratio"] = agreement_ratio
        e["_score"] = max(float(e.get("_score", 0.0)), 0.5 + 0.5 * agreement_ratio)

    for r in agreed_relations:
        matching_teachers = []
        for i, teacher_rels in enumerate(grouped_rels_positive):
            if any(_relation_key(tr) == _relation_key(r) for tr in teacher_rels):
                matching_teachers.append(teacher_names[i])
        r["_teachers"] = matching_teachers
        agreement_ratio = len(matching_teachers) / max(len(teacher_outputs), 1)
        r["_agreement_ratio"] = agreement_ratio
        s_score = float(r.get("_schema_score", 0.5))
        r["_score"] = s_score * (0.5 + 0.5 * agreement_ratio)

    # Layer 4: gold consistency.  Gold is preserved regardless of schema status.
    final_entities, final_relations = purify_gold_consistency(
        agreed_entities,
        agreed_relations,
        gold_entities,
        gold_relations,
    )

    # Evidence targets: gold labels decide what, teacher evidence decides why.
    if task_type == "ner":
        evidence_entities = _align_teacher_entities_to_gold(gold_entities, grouped_ents, teacher_names) if gold_entities else agreed_entities
        purified_evidence = _build_purified_evidence_ner(evidence_entities, teacher_names)
    else:
        evidence_relations = (
            _align_teacher_relations_to_gold(gold_relations, grouped_rels_positive, teacher_names, text=text, schema=schema_obj)
            if gold_relations else agreed_relations
        )
        purified_evidence = _build_purified_evidence_re(evidence_relations, teacher_names)

    # Module D: teacher conflicts plus schema-status negatives.
    contrastive_candidates = _find_teacher_conflicts(
        grouped_ents if task_type == "ner" else grouped_rels_positive,
        task_type,
        teacher_names,
        schema=schema_obj,
        text=text,
    )

    if task_type == "re":
        seen_neg_keys = set()
        for neg in schema_negative_candidates:
            key = _relation_key(neg)
            if key in seen_neg_keys:
                continue
            seen_neg_keys.add(key)
            pos = _best_gold_relation_for_negative(gold_relations, neg)
            contrastive_candidates.append({
                "positive": pos,
                "negative": neg,
                "source": neg.get("source", "schema_status_negative"),
                "schema_status": neg.get("schema_status", ""),
            })

    # Verify examples: keep teacher identity, do not relabel here.
    verify_examples: List[Dict[str, Any]] = []
    for t_out in teacher_outputs:
        for vex in t_out.get("verify_examples", []) or []:
            item = dict(vex)
            item["teacher"] = t_out.get("teacher", "")
            verify_examples.append(item)

    report = {
        "num_teachers": len(teacher_outputs),
        "teacher_names": teacher_names,
        "locatable_removed": loc_removed,
        "invalid_entity_label_removed": invalid_entity_label_removed,
        "invalid_relation_label_removed": invalid_relation_label_removed,
        "schema_unseen_count": schema_unseen_count,
        "schema_status_counts": dict(schema_status_counts),
        "agreed_entities": len(agreed_entities),
        "agreed_relations": len(agreed_relations),
        "gold_entities": len(gold_entities),
        "gold_relations": len(gold_relations),
        "conflicts_found": len(contrastive_candidates),
        "schema_negative_candidates": len(schema_negative_candidates),
        "task_type": task_type,
        "schema_policy": schema_obj.get("schema_policy", {}),
    }

    return {
        "purified_evidence": purified_evidence,
        "purified_entities": final_entities,
        "purified_relations": final_relations,
        "verify_examples": verify_examples,
        "contrastive_candidates": contrastive_candidates,
        "schema_invalid_negatives": schema_negative_candidates,  # backward-compatible name
        "schema_negative_candidates": schema_negative_candidates,
        "report": report,
    }
