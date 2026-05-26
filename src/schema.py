"""SPRD Schema Module: label-hard, pattern-soft schema priors.

Design rationale for MGBIE/SPRD:
- Entity labels (12) and relation labels (6) are hard constraints.
- head_type-relation-tail_type combinations are frequency-aware priors, not
  absolute semantic laws. The dataset has many long-tail combinations, so
  low-frequency observed patterns must not be filtered as invalid.
- Gold annotations are protected downstream; schema priors are mainly used to
  score teacher candidates and to construct useful hard negatives.

Canonical schema dict returned by load_schema():
{
    "entity_types": set[str],
    "relation_types": set[str],
    "relation_patterns": {
        "AFF": {
            "total": 1381,
            "patterns": [
                {"head": "GENE", "tail": "TRT", "count": 531,
                 "freq": 0.3845, "status": "core"},
                ...
            ],
        },
        ...
    },
    "relation_pattern_index": {"AFF": {("GENE", "TRT"): {...}}},
    "relation_constraints": {"AFF": [{"head": ["GENE"], "tail": ["TRT"], ...}]},
    "triggers": {"AFF": [...]},
    "schema_policy": {...},
}

Status semantics:
- core: frequent relation pattern; strong positive prior.
- observed: observed but not dominant; normal positive prior.
- rare: observed long-tail pattern; preserve if text/gold/teacher agreement supports it.
- prior: hand-written prior pattern without data count.
- label_only: no pattern registry for this relation; only label validity is known.
- unseen: label-valid but not observed/registered; not a hard gold filter, but useful as negative prior.
- invalid_entity / invalid_relation: hard invalid labels.
"""

from __future__ import annotations

import logging
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import yaml

logger = logging.getLogger(__name__)

# ============================================================
# Default label sets and weak domain priors
# ============================================================

DEFAULT_ENTITY_TYPES: Set[str] = {
    "CROP", "VAR", "TRT", "GST", "GENE", "QTL", "MRK", "CHR", "BM", "CROSS", "ABS", "BIS"
}

DEFAULT_RELATION_TYPES: Set[str] = {"CON", "USE", "HAS", "AFF", "OCI", "LOI"}

# These are weak priors only. Data-derived exact patterns should dominate.
DEFAULT_RELATION_CONSTRAINTS: Dict[str, List[Dict[str, List[str]]]] = {
    "CON": [{"head": ["VAR", "CROSS", "CROP"], "tail": ["CROP", "VAR"]}],
    "USE": [{"head": ["VAR", "CROP", "CROSS", "BM", "GENE", "MRK", "QTL"], "tail": ["BM", "GENE", "MRK", "QTL", "TRT", "CROP", "VAR", "CROSS"]}],
    "HAS": [{"head": ["VAR", "CROP", "CROSS", "GENE", "QTL", "BM"], "tail": ["TRT", "GENE", "ABS", "BIS", "VAR", "QTL"]}],
    "AFF": [{"head": ["ABS", "BIS", "GENE", "MRK", "QTL", "TRT", "VAR", "BM"], "tail": ["TRT", "GENE", "ABS", "BIS", "VAR", "CROP", "GST"]}],
    "OCI": [{"head": ["TRT", "ABS", "BIS", "VAR", "GST"], "tail": ["GST", "TRT", "ABS", "VAR", "CROSS", "CROP"]}],
    "LOI": [{"head": ["MRK", "QTL", "GENE", "CHR", "TRT", "BM", "ABS", "VAR"], "tail": ["CHR", "QTL", "TRT", "GENE", "MRK", "GST", "VAR", "BIS"]}],
}

DEFAULT_TRIGGERS: Dict[str, List[str]] = {
    "CON": ["属于", "为", "是", "品种", "作物", "材料", "来源"],
    "USE": ["采用", "利用", "通过", "选育", "培育", "杂交", "诱变", "筛选", "鉴定"],
    "HAS": ["具有", "表现为", "性状", "抗", "高产", "优质", "耐", "含量", "株高", "产量"],
    "AFF": ["影响", "调控", "关联", "控制", "导致", "提高", "降低", "响应", "显著", "相关"],
    "OCI": ["发生于", "测定于", "在", "期间", "时期", "阶段", "条件下", "处理"],
    "LOI": ["定位于", "位于", "连锁", "关联区间", "染色体", "区间", "标记", "QTL", "LOD"],
}

DEFAULT_ENTITY_DESCRIPTIONS: Dict[str, str] = {
    "CROP": "crop species or crop category",
    "VAR": "cultivar, variety, accession, germplasm, or plant material",
    "TRT": "trait, phenotype, agronomic property, content, compound, or measurement",
    "GST": "growth stage or developmental stage",
    "GENE": "gene symbol, gene name, allele, transcript, or gene-family name",
    "QTL": "quantitative trait locus or QTL identifier",
    "MRK": "molecular marker, SNP, SSR, or marker identifier",
    "CHR": "chromosome, linkage group, physical/genetic region, or locus location",
    "BM": "breeding, experimental, statistical, genetic, mapping, or analysis method",
    "CROSS": "cross combination, parent combination, hybrid combination, or pedigree",
    "ABS": "abiotic stress, environmental stress, or non-biological treatment",
    "BIS": "biotic stress, disease, pest, pathogen, or biological pressure",
}

DEFAULT_RELATION_DESCRIPTIONS: Dict[str, str] = {
    "CON": "contains, belongs-to, category, component, alias, or linked-content relation",
    "USE": "uses, adopts, utilizes, applies, or is developed by",
    "HAS": "has, carries, exhibits, contains, or is characterized by",
    "AFF": "affects, regulates, controls, is associated with, or is correlated with",
    "OCI": "occurs in, is observed in, is measured under, or is detected during",
    "LOI": "is located in, mapped to, linked to, positioned near, or associated with a locus",
}

DEFAULT_SCHEMA_POLICY: Dict[str, Any] = {
    # A pattern is core if count >= min_core_count and it lies in the first
    # core_coverage mass within its relation label.
    "min_core_count": 5,
    "min_observed_count": 3,
    "core_coverage": 0.95,
    # These statuses count as schema-valid for legacy boolean checks.
    "valid_statuses": ["core", "observed", "rare", "prior", "label_only"],
    # Prompt display only; do not dump all 180 combinations into the LLM prompt.
    "prompt_top_k": 10,
}


# ============================================================
# Normalization helpers
# ============================================================

def _normalize_label(value: Any) -> str:
    return str(value or "").strip().upper()


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [_normalize_label(k) for k in value.keys()]
    if isinstance(value, (list, tuple, set)):
        return [_normalize_label(v) for v in value]
    return [_normalize_label(value)]


def get_entity_labels(schema: Optional[Dict[str, Any]] = None) -> Set[str]:
    """Return normalized legal entity labels.

    This helper keeps downstream code schema-driven. It intentionally preserves
    the module defaults / loaded YAML schema instead of hard-coding a reduced
    four-label set in data_loader, train, or evaluate.
    """
    if schema:
        values = schema.get("entity_types")
        if values:
            return {label for label in _as_list(values) if label}
    return set(DEFAULT_ENTITY_TYPES)


def get_relation_labels(schema: Optional[Dict[str, Any]] = None) -> Set[str]:
    """Return normalized legal relation labels."""
    if schema:
        values = schema.get("relation_types")
        if values:
            return {label for label in _as_list(values) if label}
    return set(DEFAULT_RELATION_TYPES)


def _pattern_key(head_type: Any, tail_type: Any) -> Tuple[str, str]:
    return _normalize_label(head_type), _normalize_label(tail_type)


def _pattern_to_pairs(pattern: Any) -> List[Tuple[str, str, int, Optional[str]]]:
    """Normalize one pattern into exact pair tuples.

    Returns list of (head, tail, count, status). For a broad pattern with
    multiple heads/tails, this intentionally expands the Cartesian product;
    use this only for YAML/default priors, not for data derivation.
    """
    if isinstance(pattern, dict):
        heads = (
            pattern.get("head") or pattern.get("heads") or pattern.get("head_type")
            or pattern.get("head_types") or pattern.get("subject") or pattern.get("subject_types")
        )
        tails = (
            pattern.get("tail") or pattern.get("tails") or pattern.get("tail_type")
            or pattern.get("tail_types") or pattern.get("object") or pattern.get("object_types")
        )
        count = int(pattern.get("count", 0) or 0)
        status = pattern.get("status")
        return [(h, t, count, status) for h in _as_list(heads) for t in _as_list(tails) if h and t]

    if isinstance(pattern, (list, tuple)) and len(pattern) >= 2:
        return [(h, t, 0, None) for h in _as_list(pattern[0]) for t in _as_list(pattern[1]) if h and t]

    return []


# ============================================================
# Pattern registry construction
# ============================================================

def _status_from_count(
    count: int,
    total: int,
    cumulative_before: int,
    policy: Dict[str, Any],
) -> str:
    min_core_count = int(policy.get("min_core_count", 5))
    min_observed_count = int(policy.get("min_observed_count", 3))
    core_coverage = float(policy.get("core_coverage", 0.95))

    if count <= 0:
        return "prior"
    if count >= min_core_count and total > 0 and (cumulative_before / total) < core_coverage:
        return "core"
    if count >= min_observed_count:
        return "observed"
    return "rare"


def _build_pattern_registry(
    counts_by_relation: Dict[str, Counter],
    relation_types: Iterable[str],
    triggers: Optional[Dict[str, List[str]]] = None,
    policy: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build relation_patterns, exact legacy constraints, and lookup index."""
    policy = {**DEFAULT_SCHEMA_POLICY, **(policy or {})}
    relation_patterns: Dict[str, Dict[str, Any]] = {}
    relation_constraints: Dict[str, List[Dict[str, Any]]] = {}
    relation_pattern_index: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = {}

    for rel in sorted(_normalize_label(r) for r in relation_types if r):
        counter = counts_by_relation.get(rel, Counter())
        total = int(sum(counter.values()))
        cumulative = 0
        patterns: List[Dict[str, Any]] = []

        for (head, tail), count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])):
            count = int(count)
            status = _status_from_count(count, total, cumulative, policy)
            freq = (count / total) if total else 0.0
            patterns.append({
                "head": head,
                "tail": tail,
                "count": count,
                "freq": round(freq, 8),
                "status": status,
            })
            cumulative += count

        relation_patterns[rel] = {
            "total": total,
            "patterns": patterns,
        }
        relation_constraints[rel] = [
            {
                "head": [p["head"]],
                "tail": [p["tail"]],
                "count": p["count"],
                "freq": p["freq"],
                "status": p["status"],
            }
            for p in patterns
        ]
        relation_pattern_index[rel] = {(p["head"], p["tail"]): p for p in patterns}

    return {
        "relation_patterns": relation_patterns,
        "relation_constraints": relation_constraints,
        "relation_pattern_index": relation_pattern_index,
        "schema_policy": policy,
    }


def _derive_from_data(data: list, policy: Optional[Dict[str, Any]] = None) -> dict:
    """Derive exact frequency-aware schema priors from annotated data.

    Important: this function preserves exact observed pairs. It does NOT merge
    heads and tails into broad Cartesian products, avoiding false valid combos.
    """
    entity_types: Set[str] = set()
    relation_types: Set[str] = set()
    counts_by_relation: Dict[str, Counter] = defaultdict(Counter)

    for sample in data or []:
        for entity in sample.get("entities", []) or []:
            label = _normalize_label(entity.get("label"))
            if label:
                entity_types.add(label)

        for rel_item in sample.get("relations", []) or []:
            relation = _normalize_label(rel_item.get("label"))
            head_type = _normalize_label(rel_item.get("head_type"))
            tail_type = _normalize_label(rel_item.get("tail_type"))
            if relation:
                relation_types.add(relation)
            if relation and head_type and tail_type:
                counts_by_relation[relation][(head_type, tail_type)] += 1
                entity_types.update([head_type, tail_type])

    registry = _build_pattern_registry(counts_by_relation, relation_types, policy=policy)
    return {
        "entity_types": entity_types,
        "relation_types": relation_types,
        **registry,
    }


def _load_patterns_from_yaml(cfg: Dict[str, Any], policy: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Read relation patterns from YAML, if present.

    Supports:
    relation_patterns:
      AFF:
        - {head: GENE, tail: TRT, count: 531}
    relation_types:
      AFF:
        allowed_patterns:
          - {head: [GENE], tail: [TRT]}
        patterns:
          - {head: GENE, tail: TRT, count: 531}
    """
    counts_by_relation: Dict[str, Counter] = defaultdict(Counter)
    explicit_status: Dict[Tuple[str, str, str], str] = {}
    seen_any = False

    def add_pattern(rel: str, pattern: Any) -> None:
        nonlocal seen_any
        rel_norm = _normalize_label(rel)
        for head, tail, count, status in _pattern_to_pairs(pattern):
            seen_any = True
            # Count 0 means hand-written prior. Keep it as count 0 and status prior unless explicit.
            counts_by_relation[rel_norm][(head, tail)] += int(count or 0)
            if status:
                explicit_status[(rel_norm, head, tail)] = str(status).strip().lower()

    top_level = cfg.get("relation_patterns") or cfg.get("allowed_patterns")
    if isinstance(top_level, dict):
        for rel, patterns in top_level.items():
            if isinstance(patterns, dict) and "patterns" in patterns:
                patterns = patterns.get("patterns")
            if isinstance(patterns, dict):
                patterns = [patterns]
            for pattern in patterns or []:
                add_pattern(rel, pattern)

    relation_types_cfg = cfg.get("relation_types")
    if isinstance(relation_types_cfg, dict):
        for rel, rel_def in relation_types_cfg.items():
            if not isinstance(rel_def, dict):
                continue
            patterns = rel_def.get("patterns") or rel_def.get("relation_patterns") or rel_def.get("allowed_patterns")
            if isinstance(patterns, dict):
                patterns = [patterns]
            for pattern in patterns or []:
                add_pattern(rel, pattern)

    if not seen_any:
        return None

    relation_types = set(counts_by_relation.keys())
    if isinstance(relation_types_cfg, dict):
        relation_types.update(_normalize_label(k) for k in relation_types_cfg.keys())
    elif isinstance(relation_types_cfg, list):
        relation_types.update(_normalize_label(x) for x in relation_types_cfg)

    registry = _build_pattern_registry(counts_by_relation, relation_types, policy=policy)

    # Restore explicit statuses where YAML gave them.
    for rel, rel_def in registry["relation_patterns"].items():
        for p in rel_def.get("patterns", []):
            key = (rel, p["head"], p["tail"])
            if key in explicit_status:
                p["status"] = explicit_status[key]
                idx = registry["relation_pattern_index"][rel][(p["head"], p["tail"])]
                idx["status"] = explicit_status[key]
        registry["relation_constraints"][rel] = [
            {"head": [p["head"]], "tail": [p["tail"]], "count": p["count"], "freq": p["freq"], "status": p["status"]}
            for p in rel_def.get("patterns", [])
        ]

    return registry


def _default_prior_registry(policy: Dict[str, Any]) -> Dict[str, Any]:
    counts_by_relation: Dict[str, Counter] = defaultdict(Counter)
    for rel, patterns in DEFAULT_RELATION_CONSTRAINTS.items():
        for pattern in patterns:
            for head, tail, _count, _status in _pattern_to_pairs(pattern):
                counts_by_relation[_normalize_label(rel)][(head, tail)] += 0
    return _build_pattern_registry(counts_by_relation, DEFAULT_RELATION_TYPES, policy=policy)


# ============================================================
# Public loading API
# ============================================================

def load_schema(config_path: str = None, data: list = None) -> dict:
    """Load schema from defaults, optional data statistics, and YAML config.

    Priority:
    1. Hard label sets come from YAML if present, otherwise data, otherwise defaults.
    2. Relation pattern priors come from YAML explicit patterns if present,
       otherwise exact data-derived counts if data is provided, otherwise weak defaults.
    3. Triggers are defaults updated by YAML.
    """
    cfg: Dict[str, Any] = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    policy = {**DEFAULT_SCHEMA_POLICY, **(cfg.get("schema_policy") or {})}

    schema: Dict[str, Any] = {
        "entity_types": set(DEFAULT_ENTITY_TYPES),
        "relation_types": set(DEFAULT_RELATION_TYPES),
        "entity_descriptions": dict(DEFAULT_ENTITY_DESCRIPTIONS),
        "relation_descriptions": dict(DEFAULT_RELATION_DESCRIPTIONS),
        "triggers": {k: list(v) for k, v in DEFAULT_TRIGGERS.items()},
        "schema_policy": policy,
    }

    derived = _derive_from_data(data or [], policy=policy) if data else None
    if derived:
        if derived.get("entity_types"):
            schema["entity_types"] = set(DEFAULT_ENTITY_TYPES) | set(derived["entity_types"])
        if derived.get("relation_types"):
            schema["relation_types"] = set(DEFAULT_RELATION_TYPES) | set(derived["relation_types"])
        schema.update({
            "relation_patterns": derived["relation_patterns"],
            "relation_pattern_index": derived["relation_pattern_index"],
            "relation_constraints": derived["relation_constraints"],
        })
    else:
        schema.update(_default_prior_registry(policy))

    if cfg.get("entity_types"):
        entity_types_cfg = cfg["entity_types"]
        schema["entity_types"] = set(_as_list(entity_types_cfg))
        if isinstance(entity_types_cfg, dict):
            schema["entity_descriptions"] = {
                _normalize_label(k): str(
                    (v or {}).get("desc")
                    or (v or {}).get("description")
                    or (v or {}).get("name")
                    or v
                )
                for k, v in entity_types_cfg.items()
            }

    if cfg.get("entity_descriptions"):
        schema["entity_descriptions"] = {
            _normalize_label(k): str(v) for k, v in (cfg.get("entity_descriptions") or {}).items()
        }

    relation_types_cfg = cfg.get("relation_types")
    if relation_types_cfg:
        schema["relation_types"] = set(_as_list(relation_types_cfg))
        if isinstance(relation_types_cfg, dict):
            schema["relation_descriptions"] = {
                _normalize_label(rel): str(
                    (rel_def or {}).get("desc")
                    or (rel_def or {}).get("description")
                    or (rel_def or {}).get("name")
                    or rel
                )
                for rel, rel_def in relation_types_cfg.items()
            }
            for rel, rel_def in relation_types_cfg.items():
                if isinstance(rel_def, dict) and rel_def.get("triggers"):
                    schema["triggers"][_normalize_label(rel)] = [str(t) for t in rel_def.get("triggers", [])]

    if cfg.get("triggers"):
        for rel, values in (cfg.get("triggers") or {}).items():
            schema["triggers"][_normalize_label(rel)] = [str(t) for t in values or []]

    yaml_registry = _load_patterns_from_yaml(cfg, policy)
    if yaml_registry:
        schema.update(yaml_registry)

    for rel in schema["relation_types"]:
        schema.setdefault("relation_patterns", {}).setdefault(rel, {"total": 0, "patterns": []})
        schema.setdefault("relation_constraints", {}).setdefault(rel, [])
        schema.setdefault("relation_pattern_index", {}).setdefault(rel, {})

    num_patterns = sum(len(v.get("patterns", [])) for v in schema.get("relation_patterns", {}).values())
    logger.info(
        "Schema loaded: %d entity types, %d relation types, %d exact relation patterns",
        len(schema["entity_types"]), len(schema["relation_types"]), num_patterns,
    )
    return schema


# ============================================================
# Hard label checks and pattern status
# ============================================================

def is_entity_type_valid(entity_type: str, schema: dict) -> bool:
    return _normalize_label(entity_type) in set(schema.get("entity_types", DEFAULT_ENTITY_TYPES))


def is_relation_type_valid(relation: str, schema: dict) -> bool:
    return _normalize_label(relation) in set(schema.get("relation_types", DEFAULT_RELATION_TYPES))


def get_schema_status(head_type: str, relation: str, tail_type: str, schema: dict = None) -> str:
    """Return frequency-aware schema status for a relation triple.

    This is the preferred API for SPRD. Do not use boolean schema validity to
    filter gold relations.
    """
    schema = schema or load_schema()
    head = _normalize_label(head_type)
    rel = _normalize_label(relation)
    tail = _normalize_label(tail_type)

    if not is_entity_type_valid(head, schema) or not is_entity_type_valid(tail, schema):
        return "invalid_entity"
    if not is_relation_type_valid(rel, schema):
        return "invalid_relation"

    index = schema.get("relation_pattern_index") or {}
    rel_index = index.get(rel, {})
    if not rel_index:
        constraints = schema.get("relation_constraints", {})
        if not constraints.get(rel):
            return "label_only"
        # Fall back to legacy constraints if index is missing.
        for pattern in constraints.get(rel, []) or []:
            for h, t, _count, status in _pattern_to_pairs(pattern):
                if h == head and t == tail:
                    return str(status or "prior").lower()
        return "unseen"

    pattern = rel_index.get((head, tail))
    if pattern:
        return str(pattern.get("status") or "observed").lower()
    return "unseen"


def get_pattern_record(head_type: str, relation: str, tail_type: str, schema: dict = None) -> Optional[Dict[str, Any]]:
    schema = schema or load_schema()
    rel = _normalize_label(relation)
    key = _pattern_key(head_type, tail_type)
    return (schema.get("relation_pattern_index") or {}).get(rel, {}).get(key)


def is_schema_valid(head_type: str, relation: str, tail_type: str, schema: dict = None) -> bool:
    """Backward-compatible boolean check.

    Valid means the labels are legal and the pattern is either observed, a weak
    prior, or no pattern registry exists. Unseen is not treated as valid.
    """
    schema = schema or load_schema()
    status = get_schema_status(head_type, relation, tail_type, schema)
    valid_statuses = set((schema.get("schema_policy") or DEFAULT_SCHEMA_POLICY).get("valid_statuses", []))
    return status in valid_statuses


def is_locatable(entity_text: str, original_text: str) -> bool:
    return _normalize_text(entity_text) in _normalize_text(original_text)


# ============================================================
# Soft scoring
# ============================================================

def schema_score(head_type: str, relation: str, tail_type: str, text: str = None, schema: dict = None) -> float:
    """Soft score for a relation candidate in [0, 1]."""
    schema = schema or load_schema()
    status = get_schema_status(head_type, relation, tail_type, schema)

    status_weights = {
        "core": 0.55,
        "observed": 0.45,
        "rare": 0.32,
        "prior": 0.30,
        "label_only": 0.25,
        "unseen": 0.08,
        "invalid_entity": 0.0,
        "invalid_relation": 0.0,
    }
    score = status_weights.get(status, 0.05)

    record = get_pattern_record(head_type, relation, tail_type, schema)
    if record and record.get("freq"):
        # Log-ish bounded boost for frequent combinations.
        score += min(float(record.get("freq", 0.0)) * 0.25, 0.15)

    if text:
        triggers = schema.get("triggers", DEFAULT_TRIGGERS).get(_normalize_label(relation), [])
        norm_text = _normalize_text(text)
        if any(_normalize_text(t) in norm_text for t in triggers):
            score += 0.25

    return max(0.0, min(score, 1.0))


def entity_type_score(entity_type: str, entity_text: str, text: str = None, schema: dict = None) -> float:
    schema = schema or {"entity_types": DEFAULT_ENTITY_TYPES}
    score = 0.0
    if is_entity_type_valid(entity_type, schema):
        score += 0.5
    if text and is_locatable(entity_text, text):
        score += 0.3
    if _normalize_label(entity_type) in {"GENE", "QTL", "MRK"}:
        score += 0.2
    elif _normalize_label(entity_type) in {"VAR", "CROP"}:
        score += 0.1
    return min(score, 1.0)


# ============================================================
# Negative classification
# ============================================================

def classify_negative(head_type: str, relation: str, tail_type: str, text: str = None, schema: dict = None) -> str:
    """Classify candidate negative type for Module D."""
    schema = schema or load_schema()
    status = get_schema_status(head_type, relation, tail_type, schema)
    if status in {"invalid_entity", "invalid_relation"}:
        return "schema_invalid_label"
    if status == "unseen":
        return "schema_unseen"

    if text:
        triggers = schema.get("triggers", DEFAULT_TRIGGERS).get(_normalize_label(relation), [])
        norm_text = _normalize_text(text)
        if any(_normalize_text(t) in norm_text for t in triggers):
            return "schema_valid_supported"
    return "schema_valid_unsupported"


# ============================================================
# Backward compatibility helpers
# ============================================================

def get_legacy_constraints(schema: dict = None) -> dict:
    """Return legacy constraints as {rel: {head: [...], tail: [...]}}.

    This intentionally merges exact pairs and should only be used by legacy code
    that cannot consume relation_patterns.
    """
    schema = schema or load_schema()
    constraints = schema.get("relation_constraints", DEFAULT_RELATION_CONSTRAINTS)
    result: Dict[str, Dict[str, List[str]]] = {}
    for rel, patterns in constraints.items():
        heads: Set[str] = set()
        tails: Set[str] = set()
        for pattern in patterns or []:
            for h, t, _count, _status in _pattern_to_pairs(pattern):
                heads.add(h)
                tails.add(t)
        result[rel] = {"head": sorted(heads), "tail": sorted(tails)}
    return result


def dump_schema_summary(schema: dict, top_k: int = 10) -> str:
    """Human-readable summary for logging/debugging."""
    lines = []
    for rel in sorted(schema.get("relation_types", [])):
        entry = schema.get("relation_patterns", {}).get(rel, {})
        patterns = entry.get("patterns", [])[:top_k]
        total = entry.get("total", 0)
        formatted = ", ".join(
            f"{p['head']}-{rel}-{p['tail']}:{p.get('count', 0)}[{p.get('status', '')}]"
            for p in patterns
        )
        lines.append(f"{rel} total={total}: {formatted}")
    return "\n".join(lines)
