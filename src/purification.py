"""Module C: Schema-aware Knowledge Purification for Multi-teacher Distillation.

Four-layer purification pipeline:
1. Text Locatability: entity must be a continuous span in original text
2. Schema Validity: relation must satisfy type constraints
3. Multi-teacher Agreement: consensus among teachers
4. Gold Consistency: cannot override gold labels

Inspired by Knowledge Purification (Jin et al., ICLR 2026).
"""

import re
import logging
from typing import List, Dict, Tuple, Optional
from collections import Counter

logger = logging.getLogger(__name__)

# 默认 schema（当前数据集），可通过参数覆盖
DEFAULT_RELATION_CONSTRAINTS = {
    "CON": {"head": ["VAR", "GENE"], "tail": ["CROP", "GENE", "CHR"]},
    "USE": {"head": ["VAR", "CROP"], "tail": ["BM"]},
    "HAS": {"head": ["VAR", "CROP"], "tail": ["TRT", "ABS"]},
    "AFF": {"head": ["ABS", "GENE", "QTL", "MRK", "BIS"], "tail": ["TRT"]},
    "OCI": {"head": ["TRT", "ABS"], "tail": ["GST"]},
    "LOI": {"head": ["MRK", "QTL", "GENE"], "tail": ["CHR", "QTL"]},
}


def _normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip().lower())


# ============================================================
# Layer 1: Text Locatability
# ============================================================

def check_text_locatability(entity_text: str, original_text: str) -> bool:
    """Check if entity is a continuous span in the original text."""
    return _normalize_text(entity_text) in _normalize_text(original_text)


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
    """Check if a relation triple satisfies schema constraints."""
    constraints = relation_constraints or DEFAULT_RELATION_CONSTRAINTS
    if relation not in constraints:
        return False
    rc = constraints[relation]
    valid_heads = rc.get("head", []) if isinstance(rc, dict) else rc[0]
    valid_tails = rc.get("tail", []) if isinstance(rc, dict) else rc[1]
    return head_type in valid_heads and tail_type in valid_tails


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

def parse_evidence_entities(evidence_text: str) -> List[Dict]:
    """Parse entities from evidence text (handles multiple formats)."""
    entities = []

    # Format 1: [ENTITY] text [TYPE] label
    pattern1 = r'\[ENTITY\]\s*(.*?)\s*\n\[TYPE\]\s*(.*?)(?=\n\[|$)'
    for m in re.finditer(pattern1, evidence_text, re.DOTALL):
        entities.append({"text": m.group(1).strip(), "label": m.group(2).strip()})

    # Format 2: [E] text [T] label
    pattern2 = r'\[E\]\s*(.*?)\s*\[T\]\s*(.*?)(?=\s*\[E\]|$)'
    for m in re.finditer(pattern2, evidence_text):
        entities.append({"text": m.group(1).strip(), "label": m.group(2).strip()})

    return entities


def parse_evidence_relations(evidence_text: str) -> List[Dict]:
    """Parse relations from evidence text (handles multiple formats)."""
    relations = []

    # Format 1: [HEAD] ... [RELATION] ... [TAIL] ...
    pattern1 = (
        r'\[HEAD\]\s*(.*?)\s*\(?\[TYPE\]\s*(.*?)\)?\s*\n'
        r'\[RELATION\]\s*(.*?)\s*\n'
        r'\[TAIL\]\s*(.*?)\s*\(?\[TYPE\]\s*(.*?)\)?\s*(?=\n\[|$)'
    )
    for m in re.finditer(pattern1, evidence_text, re.DOTALL):
        relations.append({
            "head": m.group(1).strip(), "head_type": m.group(2).strip(),
            "label": m.group(3).strip(),
            "tail": m.group(4).strip(), "tail_type": m.group(5).strip(),
        })

    # Format 2: [H] ... [T] ... [R] ... [O] ... [T] ...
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
