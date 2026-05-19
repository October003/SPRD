"""SPRD Schema Module: Multi-pattern schema validation with hard/soft constraints.

Three-layer schema:
  Level 1: Label sets (entity_types, relation_types) — hard constraint
  Level 2: Relation semantic constraints (allowed_patterns per relation) — hard constraint
  Level 3: Soft constraints (triggers, training frequency) — scoring only

Usage:
  schema = load_schema("configs/schema.yaml")  # or load_schema(data=training_data)
  is_schema_valid("VAR", "HAS", "TRT", schema)  # True
  is_schema_valid("VAR", "HAS", "BM", schema)   # False (BM not in HAS patterns)
  schema_score("VAR", "HAS", "TRT", text, schema)  # 1.0 (valid + trigger match)
"""

import os
import re
import yaml
import logging
from typing import Dict, List, Set, Optional, Tuple
from collections import Counter

logger = logging.getLogger(__name__)

# ============================================================
# Default Schema (README: 12 entity types, 6 relation types)
# ============================================================

DEFAULT_ENTITY_TYPES = {"CROP", "VAR", "TRT", "GST", "GENE", "QTL", "MRK", "CHR", "BM", "CROSS", "ABS", "BIS"}

DEFAULT_RELATION_TYPES = {"CON", "USE", "HAS", "AFF", "OCI", "LOI"}

DEFAULT_RELATION_CONSTRAINTS = {
    "CON": [
        {"head": ["VAR", "CROSS"], "tail": ["CROP"]},
    ],
    "USE": [
        {"head": ["VAR", "CROP", "CROSS"], "tail": ["BM"]},
    ],
    "HAS": [
        {"head": ["VAR", "CROP", "CROSS"], "tail": ["TRT"]},
    ],
    "AFF": [
        {"head": ["ABS", "BIS"], "tail": ["TRT"]},
        {"head": ["GENE", "MRK", "QTL"], "tail": ["TRT"]},
    ],
    "OCI": [
        {"head": ["TRT", "ABS", "BIS"], "tail": ["GST"]},
    ],
    "LOI": [
        {"head": ["MRK", "QTL", "GENE"], "tail": ["CHR", "QTL"]},
    ],
}

DEFAULT_TRIGGERS = {
    "CON": ["属于", "为", "是", "品种", "作物"],
    "USE": ["采用", "利用", "通过", "选育", "培育", "杂交", "诱变"],
    "HAS": ["具有", "表现为", "性状", "抗", "高产", "优质", "耐"],
    "AFF": ["影响", "调控", "关联", "控制", "导致", "提高", "降低", "响应"],
    "OCI": ["发生于", "测定于", "在", "期间", "时期", "阶段"],
    "LOI": ["定位于", "位于", "连锁", "关联区间", "染色体", "区间"],
}


# ============================================================
# Schema Loading
# ============================================================

def load_schema(config_path: str = None, data: list = None) -> dict:
    """Load schema from YAML config, with optional data-derived overrides.

    Priority: YAML config > data auto-detect > defaults.

    Returns schema dict with keys:
      entity_types: set of entity type strings
      relation_types: set of relation type strings
      relation_constraints: {rel: [{"head": [...], "tail": [...]}]}
      triggers: {rel: [trigger_words]}
    """
    schema = {
        "entity_types": set(DEFAULT_ENTITY_TYPES),
        "relation_types": set(DEFAULT_RELATION_TYPES),
        "relation_constraints": dict(DEFAULT_RELATION_CONSTRAINTS),
        "triggers": dict(DEFAULT_TRIGGERS),
    }

    # Derive from data if provided
    if data:
        derived = _derive_from_data(data)
        schema["entity_types"] = derived.get("entity_types", schema["entity_types"])
        schema["relation_types"] = derived.get("relation_types", schema["relation_types"])
        # Merge derived constraints (add patterns not in default)
        for rel, patterns in derived.get("relation_constraints", {}).items():
            if rel not in schema["relation_constraints"]:
                schema["relation_constraints"][rel] = patterns
            else:
                _merge_patterns(schema["relation_constraints"][rel], patterns)

    # YAML config overrides
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        if cfg.get("entity_types"):
            schema["entity_types"] = set(cfg["entity_types"].keys()) if isinstance(cfg["entity_types"], dict) else set(cfg["entity_types"])

        if cfg.get("relation_types"):
            rt = cfg["relation_types"]
            if isinstance(rt, dict):
                schema["relation_types"] = set(rt.keys())
                # Parse allowed_patterns from YAML
                for rel_name, rel_def in rt.items():
                    if isinstance(rel_def, dict) and rel_def.get("allowed_patterns"):
                        schema["relation_constraints"][rel_name] = rel_def["allowed_patterns"]
                    if isinstance(rel_def, dict) and rel_def.get("triggers"):
                        schema["triggers"][rel_name] = rel_def["triggers"]
            else:
                schema["relation_types"] = set(rt)

    logger.info(
        f"Schema loaded: {len(schema['entity_types'])} entity types, "
        f"{len(schema['relation_types'])} relation types, "
        f"{sum(len(v) for v in schema['relation_constraints'].values())} relation patterns"
    )
    return schema


def _derive_from_data(data: list) -> dict:
    """Derive schema from training data statistics."""
    entity_types = set()
    relation_types = set()
    relation_combos = {}  # rel -> set of (head_type, tail_type)

    for sample in data:
        for e in sample.get("entities", []):
            if e.get("label"):
                entity_types.add(e["label"])
        for r in sample.get("relations", []):
            rel = r.get("label", "")
            ht = r.get("head_type", "")
            tt = r.get("tail_type", "")
            if rel:
                relation_types.add(rel)
                if rel not in relation_combos:
                    relation_combos[rel] = set()
                if ht and tt:
                    relation_combos[rel].add((ht, tt))

    # Convert to allowed_patterns format
    relation_constraints = {}
    for rel, combos in relation_combos.items():
        head_types = sorted(set(ht for ht, _ in combos))
        tail_types = sorted(set(tt for _, tt in combos))
        relation_constraints[rel] = [{"head": head_types, "tail": tail_types}]

    return {
        "entity_types": entity_types,
        "relation_types": relation_types,
        "relation_constraints": relation_constraints,
    }


def _merge_patterns(existing: list, new_patterns: list):
    """Merge new patterns into existing pattern list, avoiding duplicates."""
    existing_set = set()
    for p in existing:
        for h in p.get("head", []):
            for t in p.get("tail", []):
                existing_set.add((h, t))

    for p in new_patterns:
        for h in p.get("head", []):
            for t in p.get("tail", []):
                if (h, t) not in existing_set:
                    # Add to existing pattern if possible, or create new
                    merged = False
                    for ep in existing:
                        if h in ep.get("head", []) and t not in ep.get("tail", []):
                            ep["tail"].append(t)
                            existing_set.add((h, t))
                            merged = True
                            break
                        if t in ep.get("tail", []) and h not in ep.get("head", []):
                            ep["head"].append(h)
                            existing_set.add((h, t))
                            merged = True
                            break
                    if not merged:
                        existing.append({"head": [h], "tail": [t]})
                        existing_set.add((h, t))


# ============================================================
# Hard Constraints (must pass, otherwise discard)
# ============================================================

def is_entity_type_valid(entity_type: str, schema: dict) -> bool:
    """Hard constraint: entity type must be in schema."""
    return entity_type in schema.get("entity_types", DEFAULT_ENTITY_TYPES)


def is_relation_type_valid(relation: str, schema: dict) -> bool:
    """Hard constraint: relation type must be in schema."""
    return relation in schema.get("relation_types", DEFAULT_RELATION_TYPES)


def is_schema_valid(head_type: str, relation: str, tail_type: str, schema: dict = None) -> bool:
    """Hard constraint: check if relation triple satisfies allowed_patterns.

    A triple is valid if it matches ANY pattern (multi-pattern support).
    """
    if schema is None:
        schema = {"relation_constraints": DEFAULT_RELATION_CONSTRAINTS}

    constraints = schema.get("relation_constraints", DEFAULT_RELATION_CONSTRAINTS)
    patterns = constraints.get(relation, [])

    if not patterns:
        # No patterns defined → check if relation exists at all
        return relation in schema.get("relation_types", DEFAULT_RELATION_TYPES)

    for p in patterns:
        valid_heads = p.get("head", [])
        valid_tails = p.get("tail", [])
        if head_type in valid_heads and tail_type in valid_tails:
            return True

    return False


def is_locatable(entity_text: str, original_text: str) -> bool:
    """Hard constraint: entity must be a continuous span in original text."""
    return _normalize_text(entity_text) in _normalize_text(original_text)


# ============================================================
# Soft Constraints (scoring, not hard filtering)
# ============================================================

def _normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip().lower())


def schema_score(head_type: str, relation: str, tail_type: str,
                 text: str = None, schema: dict = None) -> float:
    """Soft constraint score for a relation triple (0.0 - 1.0).

    Components:
      - type_pattern_valid: 0.4 (hard valid = 0.4, invalid = 0.0)
      - trigger_match: 0.3 (if text provided and trigger words match)
      - pattern_specificity: 0.2 (more specific pattern = higher score)
      - base: 0.1
    """
    score = 0.1  # base

    if schema is None:
        schema = {"relation_constraints": DEFAULT_RELATION_CONSTRAINTS, "triggers": DEFAULT_TRIGGERS}

    # Type pattern validity
    if is_schema_valid(head_type, relation, tail_type, schema):
        score += 0.4

    # Trigger word match
    if text:
        triggers = schema.get("triggers", DEFAULT_TRIGGERS).get(relation, [])
        text_lower = _normalize_text(text)
        if any(t in text_lower for t in triggers):
            score += 0.3

    # Pattern specificity: fewer types in pattern = more specific = higher score
    constraints = schema.get("relation_constraints", DEFAULT_RELATION_CONSTRAINTS)
    patterns = constraints.get(relation, [])
    if patterns:
        for p in patterns:
            if head_type in p.get("head", []) and tail_type in p.get("tail", []):
                # Specificity: 1/(head_count * tail_count) normalized
                specificity = 1.0 / (len(p.get("head", [])) * len(p.get("tail", [])))
                score += specificity * 0.2
                break

    return min(score, 1.0)


def entity_type_score(entity_type: str, entity_text: str, text: str = None, schema: dict = None) -> float:
    """Soft constraint score for an entity (0.0 - 1.0)."""
    score = 0.0

    if schema is None:
        schema = {"entity_types": DEFAULT_ENTITY_TYPES}

    if is_entity_type_valid(entity_type, schema):
        score += 0.5

    if text and is_locatable(entity_text, text):
        score += 0.3

    # Type specificity bonus (rarer types get higher score)
    if entity_type in ("GENE", "QTL", "MRK"):
        score += 0.2  # specific types
    elif entity_type in ("VAR", "CROP"):
        score += 0.1  # common types

    return min(score, 1.0)


# ============================================================
# Schema-valid Hard Negative Classification
# ============================================================

def classify_negative(head_type: str, relation: str, tail_type: str,
                      text: str = None, schema: dict = None) -> str:
    """Classify a negative example type for Module D.

    Returns:
      "schema_invalid": type combination not allowed in schema
      "schema_valid_unsupported": type combination allowed but no text evidence
      "schema_valid_supported": type combination allowed and text evidence exists (should not be negative)
    """
    if not is_schema_valid(head_type, relation, tail_type, schema):
        return "schema_invalid"

    # Check if text supports it (basic trigger check)
    if text:
        triggers = (schema or {}).get("triggers", DEFAULT_TRIGGERS).get(relation, [])
        text_lower = _normalize_text(text)
        if any(t in text_lower for t in triggers):
            return "schema_valid_supported"

    return "schema_valid_unsupported"


# ============================================================
# Backward Compatibility
# ============================================================

def get_legacy_constraints(schema: dict = None) -> dict:
    """Get legacy-format constraints for backward compatibility.

    Returns {rel: {"head": [...], "tail": [...]}} with first pattern per relation.
    """
    if schema is None:
        return {rel: patterns[0] if patterns else {"head": [], "tail": []}
                for rel, patterns in DEFAULT_RELATION_CONSTRAINTS.items()}

    constraints = schema.get("relation_constraints", DEFAULT_RELATION_CONSTRAINTS)
    result = {}
    for rel, patterns in constraints.items():
        if patterns:
            # Merge all patterns into one for legacy format
            all_heads = set()
            all_tails = set()
            for p in patterns:
                all_heads.update(p.get("head", []))
                all_tails.update(p.get("tail", []))
            result[rel] = {"head": sorted(all_heads), "tail": sorted(all_tails)}
    return result
