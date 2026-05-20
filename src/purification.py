"""Module C: Schema-aware Knowledge Purification for Multi-teacher Distillation.

Four-layer purification pipeline with hard/soft scoring:
1. Text Locatability (hard): entity must be a continuous span in original text
2. Schema Validity (hard): relation must satisfy allowed_patterns
3. Multi-teacher Agreement (soft): consensus among teachers
4. Gold Consistency (hard): cannot override gold labels

Inspired by Knowledge Purification (Jin et al., ICLR 2026).
"""

import re
import logging
from typing import List, Dict, Tuple, Optional
from collections import Counter

logger = logging.getLogger(__name__)

# Import from centralized schema module
from schema import (
    DEFAULT_RELATION_CONSTRAINTS, DEFAULT_ENTITY_TYPES, DEFAULT_RELATION_TYPES,
    is_schema_valid, is_locatable, schema_score, get_legacy_constraints,
)


def _normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip().lower())


# ============================================================
# Layer 1: Text Locatability
# ============================================================

def check_text_locatability(entity_text: str, original_text: str) -> bool:
    """Check if entity is a continuous span in the original text. Delegates to schema.is_locatable."""
    return is_locatable(entity_text, original_text)


def check_evidence_locatability(evidence: str, original_text: str) -> bool:
    """Check if evidence span can be found in original text."""
    if not evidence or evidence.lower() in ("not found", "not supported", ""):
        return False
    return _normalize_text(evidence) in _normalize_text(original_text)


def purify_locatability(
    entities: List[Dict],
    relations: List[Dict],
    original_text: str,
) -> Tuple[List[Dict], List[Dict]]:
    """Layer 1: Filter entities/relations that cannot be located in text."""
    purified_entities = []
    for e in entities:
        if check_text_locatability(e["text"], original_text):
            purified_entities.append(e)
        else:
            logger.debug(f"Locatability filter: '{e['text']}' not found in text")

    purified_relations = []
    for r in relations:
        head_ok = check_text_locatability(r["head"], original_text)
        tail_ok = check_text_locatability(r["tail"], original_text)
        if head_ok and tail_ok:
            purified_relations.append(r)
        else:
            logger.debug(f"Locatability filter: relation ({r['head']}, {r['tail']}) not locatable")

    return purified_entities, purified_relations


# ============================================================
# Layer 2: Schema Validity
# ============================================================

def check_schema_validity(head_type: str, relation: str, tail_type: str,
                          relation_constraints: dict = None) -> bool:
    """Check if a relation triple satisfies schema constraints (multi-pattern)."""
    if relation_constraints is not None:
        # Build schema dict for is_schema_valid
        schema = {"relation_constraints": relation_constraints}
    else:
        schema = None
    return is_schema_valid(head_type, relation, tail_type, schema)


def purify_schema(
    relations: List[Dict],
    relation_constraints: dict = None,
) -> List[Dict]:
    """Layer 2: Filter relations that violate schema constraints."""
    purified = []
    for r in relations:
        if check_schema_validity(r.get("head_type", ""), r.get("label", ""), r.get("tail_type", ""), relation_constraints):
            purified.append(r)
        else:
            logger.debug(
                f"Schema filter: {r.get('head_type')}-{r.get('label')}-{r.get('tail_type')} violates schema"
            )
    return purified


# ============================================================
# Layer 3: Multi-teacher Agreement
# ============================================================

def _split_blocks(text: str, start_tag: str) -> List[str]:
    """Split text into blocks at each occurrence of start_tag."""
    pattern = rf'(?={re.escape(start_tag)})'
    return [b.strip() for b in re.split(pattern, text) if b.strip()]


def _extract_field(block: str, tag: str) -> str:
    """Extract the value of [TAG] from a block."""
    m = re.search(re.escape(f'[{tag}]') + r'\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
    return m.group(1).strip() if m else ""


def _parse_typed_span(text: str) -> Tuple[str, str]:
    """Parse 'text ([TYPE] type)' or '[TYPE] type' into (text, type)."""
    m = re.match(r'(.*?)\s*\(\[TYPE\]\s*(.*?)\)', text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    # Fallback: just [TYPE]
    m2 = re.match(r'\[TYPE\]\s*(.*)', text)
    if m2:
        return "", m2.group(1).strip()
    return text.strip(), ""


def parse_evidence_entities(evidence_text: str) -> List[Dict]:
    """Parse entities from evidence text using block-splitting.

    Extracts: text, label, evidence_span, context_trigger, boundary_reason, schema_note.
    """
    entities = []

    # Format 1: [ENTITY] blocks with optional evidence fields
    for block in _split_blocks(evidence_text, "[ENTITY]"):
        ent_text = _extract_field(block, "ENTITY")
        ent_type = _extract_field(block, "TYPE")
        if not ent_text or not ent_type:
            continue
        entities.append({
            "text": ent_text,
            "label": ent_type,
            "evidence_span": _extract_field(block, "EVIDENCE_SPAN") or ent_text,
            "context_trigger": _extract_field(block, "CONTEXT_TRIGGER") or "",
            "boundary_reason": _extract_field(block, "BOUNDARY_REASON") or "",
            "schema_note": _extract_field(block, "SCHEMA_NOTE") or "",
        })

    # Format 2: [E] text [T] label (compact format)
    if not entities:
        pattern2 = r'\[E\]\s*(.*?)\s*\[T\]\s*(.*?)(?=\s*\[E\]|$)'
        for m in re.finditer(pattern2, evidence_text):
            entities.append({"text": m.group(1).strip(), "label": m.group(2).strip()})

    return entities


def parse_evidence_relations(evidence_text: str) -> List[Dict]:
    """Parse relations from evidence text using block-splitting.

    Extracts: head, head_type, label, tail, tail_type,
              evidence, trigger, schema_note, head_role, tail_role.
    """
    relations = []

    # Format 1: [HEAD] blocks with optional evidence fields
    for block in _split_blocks(evidence_text, "[HEAD]"):
        head_line = _extract_field(block, "HEAD")
        tail_line = _extract_field(block, "TAIL")
        rel = _extract_field(block, "RELATION")
        if not head_line or not tail_line or not rel:
            continue

        head, head_type = _parse_typed_span(head_line)
        tail, tail_type = _parse_typed_span(tail_line)

        relations.append({
            "head": head,
            "head_type": head_type,
            "label": rel,
            "tail": tail,
            "tail_type": tail_type,
            "evidence": _extract_field(block, "EVIDENCE_SENTENCE") or "",
            "trigger": _extract_field(block, "TRIGGER") or "",
            "schema_note": _extract_field(block, "SCHEMA") or "",
            "head_role": _extract_field(block, "HEAD_ROLE") or "",
            "tail_role": _extract_field(block, "TAIL_ROLE") or "",
        })

    # Format 2: [H] ... [T] ... [R] ... [O] ... [T] ... (compact format)
    if not relations:
        pattern2 = r'\[H\]\s*(.*?)\s*\[T\]\s*(.*?)\s*\[R\]\s*(.*?)\s*\[O\]\s*(.*?)\s*\[T\]\s*(.*?)(?=\s*\[H\]|$)'
        for m in re.finditer(pattern2, evidence_text):
            relations.append({
                "head": m.group(1).strip(), "head_type": m.group(2).strip(),
                "label": m.group(3).strip(),
                "tail": m.group(4).strip(), "tail_type": m.group(5).strip(),
            })

    return relations


def compute_entity_agreement(
    teacher_entities: List[List[Dict]],
) -> List[Dict]:
    """Compute agreement across teachers for entities.

    Returns entities that appear in majority of teachers.
    Uses normalized text matching for robustness.
    """
    if not teacher_entities:
        return []

    # Count entity occurrences across teachers
    entity_votes: Dict[Tuple[str, str], int] = Counter()
    entity_examples: Dict[Tuple[str, str], Dict] = {}

    for teacher_ents in teacher_entities:
        seen = set()
        for e in teacher_ents:
            key = (_normalize_text(e["text"]), e["label"])
            if key not in seen:
                entity_votes[key] += 1
                entity_examples[key] = e
                seen.add(key)

    num_teachers = len(teacher_entities)
    threshold = num_teachers // 2 + 1  # strict majority vote

    agreed = []
    for key, count in entity_votes.items():
        if count >= threshold:
            agreed.append(entity_examples[key])

    return agreed


def compute_relation_agreement(
    teacher_relations: List[List[Dict]],
) -> List[Dict]:
    """Compute agreement across teachers for relations."""
    if not teacher_relations:
        return []

    relation_votes: Dict[Tuple, int] = Counter()
    relation_examples: Dict[Tuple, Dict] = {}

    for teacher_rels in teacher_relations:
        seen = set()
        for r in teacher_rels:
            key = (
                _normalize_text(r["head"]), r.get("head_type", ""),
                r.get("label", ""),
                _normalize_text(r["tail"]), r.get("tail_type", ""),
            )
            if key not in seen:
                relation_votes[key] += 1
                relation_examples[key] = r
                seen.add(key)

    num_teachers = len(teacher_relations)
    threshold = num_teachers // 2 + 1

    agreed = []
    for key, count in relation_votes.items():
        if count >= threshold:
            agreed.append(relation_examples[key])

    return agreed


def purify_multi_teacher_agreement(
    multi_teacher_evidence: List[str],
    task_type: str,
) -> Tuple[List[Dict], List[Dict]]:
    """Layer 3: Filter by multi-teacher agreement.

    Parse evidence from each teacher, then keep entities/relations
    that appear in majority of teachers.
    """
    if not multi_teacher_evidence:
        return [], []

    if task_type == "ner":
        all_entities = [parse_evidence_entities(ev) for ev in multi_teacher_evidence]
        agreed_entities = compute_entity_agreement(all_entities)
        return agreed_entities, []
    else:
        all_relations = [parse_evidence_relations(ev) for ev in multi_teacher_evidence]
        agreed_relations = compute_relation_agreement(all_relations)
        return [], agreed_relations


# ============================================================
# Layer 4: Gold Consistency
# ============================================================

def purify_gold_consistency(
    entities: List[Dict],
    relations: List[Dict],
    gold_entities: List[Dict],
    gold_relations: List[Dict],
) -> Tuple[List[Dict], List[Dict]]:
    """Layer 4: Ensure purified output doesn't contradict gold labels.

    - Gold entities/relations are always preserved
    - Purified additions must not conflict with gold
    - For entities: same text + different type = conflict
    - For relations: same head+tail + different relation = conflict
    """
    # Build gold lookup
    gold_ent_keys = {(_normalize_text(e["text"]), e["label"]) for e in gold_entities}
    gold_ent_texts = {_normalize_text(e["text"]) for e in gold_entities}

    gold_rel_keys = {
        (_normalize_text(r["head"]), r.get("label", ""), _normalize_text(r["tail"]))
        for r in gold_relations
    }
    gold_rel_pairs = {
        (_normalize_text(r["head"]), _normalize_text(r["tail"]))
        for r in gold_relations
    }

    # Filter entities: remove conflicts with gold
    purified_entities = list(gold_entities)  # always include gold
    for e in entities:
        key = (_normalize_text(e["text"]), e["label"])
        text_key = _normalize_text(e["text"])
        if key in gold_ent_keys:
            continue  # already in gold
        if text_key in gold_ent_texts:
            continue  # same text, different type = conflict
        purified_entities.append(e)

    # Filter relations: remove conflicts with gold
    purified_relations = list(gold_relations)  # always include gold
    for r in relations:
        key = (
            _normalize_text(r["head"]), r.get("label", ""),
            _normalize_text(r["tail"]),
        )
        pair_key = (_normalize_text(r["head"]), _normalize_text(r["tail"]))
        if key in gold_rel_keys:
            continue  # already in gold
        if pair_key in gold_rel_pairs:
            continue  # same pair, different relation = conflict
        purified_relations.append(r)

    return purified_entities, purified_relations


# ============================================================
# Full Purification Pipeline
# ============================================================

def purify_multi_teacher_output(
    multi_teacher_evidence: List[str],
    original_text: str,
    task_type: str,
    gold_entities: Optional[List[Dict]] = None,
    gold_relations: Optional[List[Dict]] = None,
    teacher_names: Optional[List[str]] = None,
    use_router: bool = True,
    relation_constraints: dict = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Full four-layer purification pipeline.

    Args:
        multi_teacher_evidence: List of evidence strings from different teachers
        original_text: The original input text
        task_type: "ner" or "re"
        gold_entities: Gold entity annotations (if available)
        gold_relations: Gold relation annotations (if available)
        teacher_names: Names of teachers (for router tracking)
        use_router: Whether to use router-based selection when multiple teachers

    Returns:
        Purified entities and relations
    """
    gold_ents = gold_entities or []
    gold_rels = gold_relations or []

    # Layer 3: Multi-teacher agreement or router-based selection
    if use_router and len(multi_teacher_evidence) > 1:
        names = teacher_names or [f"teacher_{i}" for i in range(len(multi_teacher_evidence))]
        router = SimpleTeacherRouter(names)
        best_idx = router.select_best_teacher(
            multi_teacher_evidence, task_type, original_text,
            gold_entities=gold_ents, gold_relations=gold_rels,
        )
        # Use best teacher's evidence, but still apply agreement as fallback
        best_evidence = [multi_teacher_evidence[best_idx]]
        agreed_entities, agreed_relations = purify_multi_teacher_agreement(
            best_evidence, task_type,
        )
        # If best teacher produced nothing, fall back to majority agreement
        if not agreed_entities and not agreed_relations:
            agreed_entities, agreed_relations = purify_multi_teacher_agreement(
                multi_teacher_evidence, task_type,
            )
    else:
        agreed_entities, agreed_relations = purify_multi_teacher_agreement(
            multi_teacher_evidence, task_type,
        )

    # Layer 1: Text locatability
    locatable_entities, locatable_relations = purify_locatability(
        agreed_entities, agreed_relations, original_text,
    )

    # Layer 2: Schema validity (for relations)
    schema_valid_relations = purify_schema(locatable_relations, relation_constraints)

    # Layer 4: Gold consistency
    final_entities, final_relations = purify_gold_consistency(
        locatable_entities, schema_valid_relations, gold_ents, gold_rels,
    )

    logger.debug(
        f"Purification: {len(multi_teacher_evidence)} teachers -> "
        f"{len(agreed_entities) + len(agreed_relations)} agreed -> "
        f"{len(locatable_entities) + len(locatable_relations)} locatable -> "
        f"{len(schema_valid_relations)} schema-valid -> "
        f"{len(final_entities) + len(final_relations)} final"
    )

    return final_entities, final_relations


# ============================================================
# Router-based Teacher Selection (from Knowledge Purification paper)
# ============================================================

class SimpleTeacherRouter:
    """Simple router for selecting best teacher per sample.

    Implements a simplified version of the Similarity-based Router from
    Knowledge Purification (Jin et al., ICLR 2026).

    Instead of training a full router, we use a heuristic based on:
    1. Teacher agreement with gold (if available)
    2. Evidence quality (locatability + schema validity)
    """

    def __init__(self, teacher_names: List[str]):
        self.teacher_names = teacher_names
        self.teacher_scores = {name: 0.0 for name in teacher_names}
        self.teacher_counts = {name: 0 for name in teacher_names}

    def select_best_teacher(
        self,
        multi_teacher_evidence: List[str],
        task_type: str,
        original_text: str,
        gold_entities: Optional[List[Dict]] = None,
        gold_relations: Optional[List[Dict]] = None,
        relation_constraints: dict = None,
    ) -> int:
        """Select the best teacher index based on evidence quality."""
        if len(multi_teacher_evidence) <= 1:
            return 0

        scores = []
        for i, evidence in enumerate(multi_teacher_evidence):
            score = 0.0

            # Parse evidence
            if task_type == "ner":
                ents = parse_evidence_entities(evidence)
                # Locatability score
                locatable = sum(
                    1 for e in ents
                    if check_text_locatability(e["text"], original_text)
                )
                score += locatable / max(len(ents), 1) * 0.4

                # Gold consistency score
                if gold_entities:
                    gold_keys = {(_normalize_text(e["text"]), e["label"]) for e in gold_entities}
                    matches = sum(
                        1 for e in ents
                        if (_normalize_text(e["text"]), e["label"]) in gold_keys
                    )
                    score += matches / max(len(gold_entities), 1) * 0.6
            else:
                rels = parse_evidence_relations(evidence)
                # Locatability score
                locatable = sum(
                    1 for r in rels
                    if check_text_locatability(r["head"], original_text)
                    and check_text_locatability(r["tail"], original_text)
                )
                score += locatable / max(len(rels), 1) * 0.3

                # Schema validity score
                schema_valid = sum(
                    1 for r in rels
                    if check_schema_validity(r.get("head_type", ""), r.get("label", ""), r.get("tail_type", ""), relation_constraints)
                )
                score += schema_valid / max(len(rels), 1) * 0.3

                # Gold consistency score
                if gold_relations:
                    gold_keys = {
                        (_normalize_text(r["head"]), r.get("label", ""), _normalize_text(r["tail"]))
                        for r in gold_relations
                    }
                    matches = sum(
                        1 for r in rels
                        if (_normalize_text(r["head"]), r.get("label", ""), _normalize_text(r["tail"])) in gold_keys
                    )
                    score += matches / max(len(gold_relations), 1) * 0.4

            scores.append(score)

        return scores.index(max(scores))

    def update_scores(self, teacher_idx: int, reward: float):
        """Update teacher scores for online learning."""
        name = self.teacher_names[teacher_idx]
        self.teacher_scores[name] += reward
        self.teacher_counts[name] += 1


# ============================================================
# Multi-teacher IE Purification (Knowledge Purification → IE)
# ============================================================

def _build_purified_evidence_ner(
    agreed_entities: List[Dict],
    teacher_names: List[str],
) -> str:
    """Build purified NER evidence from agreed teacher outputs.

    Uses teacher-generated evidence fields (evidence_span, context_trigger,
    boundary_reason, schema_note) when available, falls back to template.
    """
    parts = []
    for e in agreed_entities:
        teachers = e.get("_teachers", teacher_names)
        teacher_str = ",".join(teachers) if isinstance(teachers, list) else str(teachers)
        evidence_span = e.get("evidence_span", e["text"])
        context_trigger = e.get("context_trigger", "")
        boundary_reason = e.get("boundary_reason", "")
        schema_note = e.get("schema_note", f"{e['label']} type entity")

        block = (
            f"[ENTITY] {e['text']}\n"
            f"[TYPE] {e['label']}\n"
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
    agreed_relations: List[Dict],
    teacher_names: List[str],
) -> str:
    """Build purified RE evidence from agreed teacher outputs.

    Uses teacher-generated evidence fields (evidence, trigger, head_role,
    tail_role, schema_note) when available, falls back to template.
    """
    parts = []
    for r in agreed_relations:
        teachers = r.get("_teachers", teacher_names)
        teacher_str = ",".join(teachers) if isinstance(teachers, list) else str(teachers)
        evidence = r.get("evidence", f"{r['head']} ... {r['tail']}")
        trigger = r.get("trigger", r.get("label", ""))
        head_role = r.get("head_role", "subject")
        tail_role = r.get("tail_role", "object")
        schema_note = r.get("schema_note", f"{r.get('head_type', '')}-{r.get('label', '')}-{r.get('tail_type', '')}")

        block = (
            f"[HEAD] {r['head']} ([TYPE] {r.get('head_type', '')})\n"
            f"[RELATION] {r.get('label', '')}\n"
            f"[TAIL] {r['tail']} ([TYPE] {r.get('tail_type', '')})\n"
            f"[EVIDENCE_SENTENCE] {evidence}\n"
            f"[TRIGGER] {trigger}\n"
            f"[SCHEMA] {schema_note}\n"
            f"[HEAD_ROLE] {head_role}\n"
            f"[TAIL_ROLE] {tail_role}\n"
            f"[TEACHER_AGREEMENT] {teacher_str}"
        )
        parts.append(block)
    return "\n\n".join(parts)


def _find_teacher_conflicts(
    teacher_parsed: List[List[Dict]],
    task_type: str,
    teacher_names: List[str],
) -> List[Dict]:
    """Find disagreements among teachers for contrastive learning.

    Returns list of conflict items with positive/negative pairs.
    """
    conflicts = []

    if task_type == "ner":
        # Collect all entity mentions across teachers
        span_teacher_labels = {}  # normalized_text -> {teacher_name: label}
        for teacher_name, entities in zip(teacher_names, teacher_parsed):
            for e in entities:
                key = _normalize_text(e["text"])
                if key not in span_teacher_labels:
                    span_teacher_labels[key] = {}
                span_teacher_labels[key][teacher_name] = e["label"]

        # Find spans with conflicting labels
        for span, labels_by_teacher in span_teacher_labels.items():
            unique_labels = set(labels_by_teacher.values())
            if len(unique_labels) > 1:
                # Pick majority as positive, minority as negative
                label_counts = Counter(labels_by_teacher.values())
                pos_label = label_counts.most_common(1)[0][0]
                neg_label = label_counts.most_common()[-1][0]
                pos_teachers = [t for t, l in labels_by_teacher.items() if l == pos_label]
                conflicts.append({
                    "span": span,
                    "positive": {"text": span, "label": pos_label},
                    "negative": {"text": span, "label": neg_label},
                    "source": "teacher_conflict",
                    "teacher_labels": labels_by_teacher,
                    "pos_teachers": pos_teachers,
                })
    else:
        # RE conflicts: same entity pair, different relations
        pair_teacher_rels = {}  # (head, tail) -> {teacher_name: relation}
        for teacher_name, relations in zip(teacher_names, teacher_parsed):
            for r in relations:
                key = (_normalize_text(r["head"]), _normalize_text(r["tail"]))
                if key not in pair_teacher_rels:
                    pair_teacher_rels[key] = {}
                pair_teacher_rels[key][teacher_name] = r

        for pair, rels_by_teacher in pair_teacher_rels.items():
            unique_rels = set(r.get("label", "") for r in rels_by_teacher.values())
            if len(unique_rels) > 1:
                rel_counts = Counter(r.get("label", "") for r in rels_by_teacher.values())
                pos_rel = rel_counts.most_common(1)[0][0]
                neg_rel = rel_counts.most_common()[-1][0]

                pos_example = None
                neg_example = None
                for teacher_name, r in rels_by_teacher.items():
                    if r.get("label") == pos_rel and pos_example is None:
                        pos_example = r
                    elif r.get("label") == neg_rel and neg_example is None:
                        neg_example = r

                if pos_example and neg_example:
                    conflicts.append({
                        "pair": pair,
                        "positive": pos_example,
                        "negative": neg_example,
                        "source": "teacher_conflict",
                        "teacher_labels": {t: r.get("label", "") for t, r in rels_by_teacher.items()},
                    })

    return conflicts


def _align_teacher_entities_to_gold(
    gold_entities: List[Dict],
    all_teacher_entities: List[List[Dict]],
    teacher_names: List[str],
) -> List[Dict]:
    """Align teacher evidence fields to gold entities.

    For each gold entity, find matching teacher outputs and copy their
    evidence fields (evidence_span, context_trigger, boundary_reason, schema_note).
    This ensures purified_evidence is teacher-derived, not a gold template.

    P0-3: gold labels decide 'what', teacher evidence decides 'why'.
    """
    aligned = []
    for gold in gold_entities:
        matches = []
        for ti, ents in enumerate(all_teacher_entities):
            for e in ents:
                if (_normalize_text(e.get("text", "")) == _normalize_text(gold.get("text", ""))
                        and e.get("label") == gold.get("label")):
                    item = dict(gold)
                    item.update({
                        "evidence_span": e.get("evidence_span", gold["text"]),
                        "context_trigger": e.get("context_trigger", ""),
                        "boundary_reason": e.get("boundary_reason", ""),
                        "schema_note": e.get("schema_note", f"{gold['label']} type entity"),
                        "_teacher": teacher_names[ti],
                    })
                    matches.append(item)

        if matches:
            # Pick teacher with most complete evidence
            best = max(
                matches,
                key=lambda x: sum(bool(x.get(k)) for k in ["evidence_span", "context_trigger", "boundary_reason", "schema_note"])
            )
            best["_teachers"] = [m["_teacher"] for m in matches]
            aligned.append(best)
        else:
            # No teacher matched — use gold with default evidence
            item = dict(gold)
            item["evidence_span"] = gold["text"]
            item["context_trigger"] = ""
            item["boundary_reason"] = ""
            item["schema_note"] = f"{gold.get('label', '')} type entity"
            item["_teachers"] = []
            aligned.append(item)

    return aligned


def _align_teacher_relations_to_gold(
    gold_relations: List[Dict],
    all_teacher_relations: List[List[Dict]],
    teacher_names: List[str],
) -> List[Dict]:
    """Align teacher evidence fields to gold relations.

    For each gold relation, find matching teacher outputs and copy their
    evidence fields (evidence, trigger, schema_note, head_role, tail_role).
    This ensures purified_evidence is teacher-derived, not a gold template.

    P0-3: gold labels decide 'what', teacher evidence decides 'why'.
    """
    aligned = []
    for gold in gold_relations:
        matches = []
        for ti, rels in enumerate(all_teacher_relations):
            for r in rels:
                same = (
                    _normalize_text(r.get("head", "")) == _normalize_text(gold.get("head", ""))
                    and r.get("label") == gold.get("label")
                    and _normalize_text(r.get("tail", "")) == _normalize_text(gold.get("tail", ""))
                )
                if same:
                    item = dict(gold)
                    item.update({
                        "evidence": r.get("evidence", ""),
                        "trigger": r.get("trigger", ""),
                        "schema_note": r.get("schema_note", ""),
                        "head_role": r.get("head_role", "subject"),
                        "tail_role": r.get("tail_role", "object"),
                        "_teacher": teacher_names[ti],
                    })
                    matches.append(item)

        if matches:
            best = max(
                matches,
                key=lambda x: sum(bool(x.get(k)) for k in ["evidence", "trigger", "schema_note", "head_role", "tail_role"])
            )
            best["_teachers"] = [m["_teacher"] for m in matches]
            aligned.append(best)
        else:
            item = dict(gold)
            item["evidence"] = f"{gold.get('head', '')} ... {gold.get('tail', '')}"
            item["trigger"] = gold.get("label", "")
            item["schema_note"] = f"{gold.get('head_type', '')}-{gold.get('label', '')}-{gold.get('tail_type', '')}"
            item["head_role"] = "subject"
            item["tail_role"] = "object"
            item["_teachers"] = []
            aligned.append(item)

    return aligned


def purify_teacher_outputs(
    teacher_outputs: List[Dict],
    gold_entities: List[Dict],
    gold_relations: List[Dict],
    text: str,
    task_type: str,
    relation_constraints: dict = None,
    schema: dict = None,
) -> Dict:
    """Multi-teacher IE purification with hard/soft scoring.

    4-layer purification:
    1. Text Locatability (hard): entity must be continuous span in text
    2. Schema Validity (hard): relation type must be valid, patterns scored softly
    3. Teacher Agreement (soft): consensus among teachers, scored by agreement count
    4. Gold Consistency (hard): gold labels always preserved

    Schema-invalid items are classified as hard negatives for Module D
    (schema-invalid negative), not silently discarded.

    Args:
        teacher_outputs: list of dicts with teacher, evidence, verification, parsed_*
        gold_entities: gold entity annotations
        gold_relations: gold relation annotations
        text: original input text
        task_type: "ner" or "re"
        relation_constraints: legacy format constraints (optional)
        schema: full schema dict with multi-pattern constraints (preferred)
    """
    # Build schema dict if not provided
    if schema is None:
        schema = {"relation_constraints": relation_constraints or DEFAULT_RELATION_CONSTRAINTS}

    teacher_names = [t.get("teacher", f"teacher_{i}") for i, t in enumerate(teacher_outputs)]
    all_parsed_entities = [t.get("parsed_entities", []) for t in teacher_outputs]
    all_parsed_relations = [t.get("parsed_relations", []) for t in teacher_outputs]

    # Layer 1: Text Locatability (hard constraint)
    locatable_entities = []
    locatable_relations = []
    loc_removed = 0

    for teacher_ents in all_parsed_entities:
        for e in teacher_ents:
            if check_text_locatability(e["text"], text):
                locatable_entities.append(e)
            else:
                loc_removed += 1

    for teacher_rels in all_parsed_relations:
        for r in teacher_rels:
            if check_text_locatability(r["head"], text) and check_text_locatability(r["tail"], text):
                locatable_relations.append(r)
            else:
                loc_removed += 1

    # Layer 2: Schema Validity — scored, not hard filtered
    # Schema-invalid items become hard negatives for Module D
    schema_valid_relations = []
    schema_invalid_negatives = []
    schema_removed = 0

    for r in locatable_relations:
        ht, rel, tt = r.get("head_type", ""), r.get("label", ""), r.get("tail_type", "")
        if check_schema_validity(ht, rel, tt, relation_constraints):
            r["_schema_score"] = schema_score(ht, rel, tt, text, schema)
            schema_valid_relations.append(r)
        else:
            # Schema-invalid: classify as hard negative for Module D
            schema_removed += 1
            schema_invalid_negatives.append({
                "head": r.get("head", ""), "head_type": ht,
                "label": rel,
                "tail": r.get("tail", ""), "tail_type": tt,
                "negative_type": "schema_invalid",
                "source": "purification",
            })

    # Layer 3: Teacher Agreement (soft scoring)
    if task_type == "ner":
        grouped_ents = []
        for teacher_ents in all_parsed_entities:
            locatable = [e for e in teacher_ents if check_text_locatability(e["text"], text)]
            grouped_ents.append(locatable)
        agreed_entities = compute_entity_agreement(grouped_ents)
        agreed_relations = []
    else:
        grouped_rels = []
        for teacher_rels in all_parsed_relations:
            locatable = [
                r for r in teacher_rels
                if check_text_locatability(r["head"], text)
                and check_text_locatability(r["tail"], text)
                and check_schema_validity(r.get("head_type", ""), r.get("label", ""), r.get("tail_type", ""), relation_constraints)
            ]
            grouped_rels.append(locatable)
        agreed_relations = compute_relation_agreement(grouped_rels)
        agreed_entities = []

    # Track teacher agreement and compute composite score
    for e in agreed_entities:
        matching_teachers = []
        for i, teacher_ents in enumerate(all_parsed_entities):
            for te in teacher_ents:
                if _normalize_text(te["text"]) == _normalize_text(e["text"]) and te.get("label") == e.get("label"):
                    matching_teachers.append(teacher_names[i])
                    break
        e["_teachers"] = matching_teachers
        # Composite score: agreement ratio + entity type specificity
        agreement_ratio = len(matching_teachers) / max(len(teacher_outputs), 1)
        e["_score"] = 0.5 + 0.5 * agreement_ratio  # [0.5, 1.0]

    for r in agreed_relations:
        matching_teachers = []
        for i, teacher_rels in enumerate(all_parsed_relations):
            for tr in teacher_rels:
                if (_normalize_text(tr["head"]) == _normalize_text(r["head"])
                        and _normalize_text(tr["tail"]) == _normalize_text(r["tail"])
                        and tr.get("label") == r.get("label")):
                    matching_teachers.append(teacher_names[i])
                    break
        r["_teachers"] = matching_teachers
        # Composite score: schema_score * agreement_ratio
        agreement_ratio = len(matching_teachers) / max(len(teacher_outputs), 1)
        s_score = r.get("_schema_score", 0.5)
        r["_score"] = s_score * (0.5 + 0.5 * agreement_ratio)

    # Layer 4: Gold Consistency — gold labels always preserved for predict target
    final_entities = list(gold_entities) if gold_entities else agreed_entities
    final_relations = list(gold_relations) if gold_relations else agreed_relations

    if not gold_entities:
        final_entities = agreed_entities
    if not gold_relations:
        final_relations = agreed_relations

    # P0-3: Build purified evidence by aligning teacher evidence to gold labels.
    # gold labels decide "what to extract" (predict target)
    # teacher evidence decides "why to extract" (evidence target)
    if task_type == "ner":
        if gold_entities:
            evidence_entities = _align_teacher_entities_to_gold(
                gold_entities, all_parsed_entities, teacher_names,
            )
        else:
            evidence_entities = agreed_entities
        purified_evidence = _build_purified_evidence_ner(evidence_entities, teacher_names)
    else:
        if gold_relations:
            evidence_relations = _align_teacher_relations_to_gold(
                gold_relations, all_parsed_relations, teacher_names,
            )
        else:
            evidence_relations = agreed_relations
        purified_evidence = _build_purified_evidence_re(evidence_relations, teacher_names)

    # Find teacher conflicts for contrastive learning (Module D)
    contrastive_candidates = _find_teacher_conflicts(
        all_parsed_entities if task_type == "ner" else all_parsed_relations,
        task_type,
        teacher_names,
    )

    # Add schema-invalid negatives to contrastive candidates
    for neg in schema_invalid_negatives:
        contrastive_candidates.append({
            "positive": None,  # no positive pair, just a hard negative
            "negative": neg,
            "source": "schema_invalid",
        })

    # Collect verify examples from teacher outputs (pre-built with correct candidate alignment)
    # Each teacher's verify_examples were built by _build_verify_candidates which preserves
    # the candidate-meta alignment after shuffling.
    verify_examples = []
    for t_out in teacher_outputs:
        teacher_vex = t_out.get("verify_examples", [])
        for vex in teacher_vex:
            vex["teacher"] = t_out.get("teacher", "")
        verify_examples.extend(teacher_vex)

    # Purification report
    report = {
        "num_teachers": len(teacher_outputs),
        "teacher_names": teacher_names,
        "locatable_removed": loc_removed,
        "schema_invalid_removed": schema_removed,
        "agreed_entities": len(agreed_entities),
        "agreed_relations": len(agreed_relations),
        "gold_entities": len(gold_entities) if gold_entities else 0,
        "gold_relations": len(gold_relations) if gold_relations else 0,
        "conflicts_found": len(contrastive_candidates),
        "task_type": task_type,
    }

    return {
        "purified_evidence": purified_evidence,
        "purified_entities": final_entities,
        "purified_relations": final_relations,
        "verify_examples": verify_examples,
        "contrastive_candidates": contrastive_candidates,
        "schema_invalid_negatives": schema_invalid_negatives,
        "report": report,
    }
