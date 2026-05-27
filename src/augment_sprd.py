"""SPRD Augmentation Pipeline: Multi-teacher Evidence + Schema-aware Purification.

Module A: Generate IE-specific structured evidence (span, trigger, schema, boundary)
Module B: Discriminative verification of candidates (supported/unsupported + error_type)
Module C: Multi-teacher schema-aware purification → consolidated supervision
Module D: Teacher conflict → contrastive candidates
"""

import json
import os
import re
import random
import logging
import argparse
from typing import List, Dict, Any, Set, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from teacher_clients import TeacherClient, TeacherConfig, load_teacher_pool
from data_loader import (
    load_jsonl, linearize_sample, linearize_entities,
    linearize_relations, save_augmented, parse_entities, parse_relations,
)
from prompts import (
    SCHEMA_EVIDENCE_PROMPTS,
    VERIFICATION_PROMPTS,
    HARD_NEGATIVE_SCHEMA_PROMPTS,
    CANDIDATE_DISCOVERY_PROMPTS,
    format_relation_schema,
    format_entity_types,
)
from purification import purify_multi_teacher_output, purify_teacher_outputs, parse_evidence_entities, parse_evidence_relations
from schema import (
    DEFAULT_ENTITY_TYPES, DEFAULT_RELATION_TYPES, DEFAULT_RELATION_CONSTRAINTS,
    load_schema, is_schema_valid, schema_score, get_legacy_constraints, get_schema_status,
)

logger = logging.getLogger(__name__)



def load_schema_from_config(config_path: str = None, data: list = None) -> dict:
    """Load schema from config/data using centralized schema module.

    Priority: config file > data auto-detect > defaults.
    """
    return load_schema(config_path=config_path, data=data)


def infer_primary_task_type(sample: Dict) -> str:
    """Infer the primary task type for a sample.

    NOTE: Do not use for SPRD augmentation — SPRD expands both NER and RE tasks.
    This is only for legacy single-task flows.
    """
    return "re" if sample.get("relations") else "ner"


def _normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip().lower())


def _parse_typed_span_for_verify(value: str) -> Tuple[str, str]:
    """Parse '晋谷21号 ([TYPE] VAR)' into ('晋谷21号', 'VAR').

    LLM verification output for RE uses typed spans in [HEAD]/[TAIL]:
      [HEAD] 晋谷21号 ([TYPE] VAR)
    Candidate meta stores plain text: head = '晋谷21号'.
    This function strips the ([TYPE] xxx) suffix for comparison.
    """
    value = value.strip()
    m = re.match(r'(.*?)\s*\(\[TYPE\]\s*(.*?)\)', value)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return value, ""


def _normalize_label(value: Any) -> str:
    """Normalize schema labels / relation names for stable matching."""
    return str(value or "").strip().lower()


# Terms that are valid BM after widening BM to include genetic/statistical
# analysis methods. If discovery finds these as BM but they are absent from gold,
# treat them as valid-but-unlabeled rather than false-positive negatives.
BM_ANALYSIS_METHOD_TERMS = {
    "gwas",
    "genome-wide association study",
    "genome wide association study",
    "genome-wide association studies",
    "genome wide association studies",
    "genome-wide association analysis",
    "genome wide association analysis",
    "association study",
    "association studies",
    "association analysis",
    "association mapping",
    "qtl mapping",
    "linkage mapping",
    "ld",
    "linkage disequilibrium",
    "genetic structure",
    "population structure",
    "structure analysis",
    "population structure analysis",
    "clustering",
    "cluster analysis",
    "phylogeny",
    "phylogenetic analysis",
    "pca",
    "principal component analysis",
    "kinship",
    "kinship analysis",
    "haplotype analysis",
    "genome scan",
    "selective sweep",
    "marker-assisted selection",
}


def _normalize_method_text(text: Any) -> str:
    text = _normalize_text(str(text or ""))
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"[()\\[\\]{},.;:]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def _is_bm_analysis_method_candidate(candidate: Dict[str, Any]) -> bool:
    """Return True for valid BM analysis-method spans.

    This prevents discovery from turning unlabeled but schema-valid analysis
    methods such as LD/clustering/phylogeny into hard negatives.
    """
    if str(candidate.get("label", "")).strip().upper() != "BM":
        return False

    text = _normalize_method_text(candidate.get("text", ""))
    if not text:
        return False

    if text in BM_ANALYSIS_METHOD_TERMS:
        return True

    # Substring rules catch spans such as "genome-wide association study (GWAS)"
    # or "phylogenetic analysis of accessions" without overgeneralizing all BM.
    indicators = [
        "genome-wide association",
        "genome wide association",
        "linkage disequilibrium",
        "genetic structure",
        "population structure",
        "association mapping",
        "qtl mapping",
        "linkage mapping",
        "cluster analysis",
        "phylogenetic",
        "principal component",
        "kinship",
        "haplotype",
        "genome scan",
        "selective sweep",
        "marker-assisted selection",
    ]
    return any(ind in text for ind in indicators)


def _is_negative_evidence_text(evidence: str) -> bool:
    value = _normalize_text(str(evidence or ""))
    return value in {
        "",
        "not supported",
        "not found",
        "none",
        "n/a",
        "na",
        "null",
        "unsupported",
        "no evidence",
    }


def _positive_evidence_fallback(text: str, candidate: Dict[str, Any], task_type: str) -> str:
    """Build a non-contradictory evidence string for gold candidates."""
    if task_type == "ner":
        span = str(candidate.get("text", "")).strip()
        return span if span and span in text else "gold annotation"

    head = str(candidate.get("head", "")).strip()
    tail = str(candidate.get("tail", "")).strip()
    if head and tail:
        # Prefer a sentence/span containing both arguments.
        for sent in re.split(r"(?<=[。！？.!?；;])\\s*", text):
            if head in sent and tail in sent:
                return sent.strip()
    return "gold annotation"


def _ner_key(candidate: Dict[str, Any]) -> Tuple[str, str]:
    """Canonical NER key: entity text + entity type.

    Do NOT match by entity text alone. A wrong-type negative often shares the
    same span as a gold entity, so text-only matching can corrupt gold blocks.
    """
    return (
        _normalize_text(str(candidate.get("text", ""))),
        _normalize_label(candidate.get("label", "")),
    )


def _re_key(candidate: Dict[str, Any], include_types: bool = True) -> Tuple[str, ...]:
    """Canonical RE key.

    include_types=True is the strict key. include_types=False is the relaxed key
    used only when the verifier omits typed spans. The relaxed key still includes
    relation + tail, never head alone.
    """
    if include_types:
        return (
            _normalize_text(str(candidate.get("head", ""))),
            _normalize_label(candidate.get("head_type", "")),
            _normalize_label(candidate.get("label", "")),
            _normalize_text(str(candidate.get("tail", ""))),
            _normalize_label(candidate.get("tail_type", "")),
        )
    return (
        _normalize_text(str(candidate.get("head", ""))),
        _normalize_label(candidate.get("label", "")),
        _normalize_text(str(candidate.get("tail", ""))),
    )


def _candidate_key(candidate: Dict[str, Any], task_type: str, include_types: bool = True) -> Tuple[str, ...]:
    if task_type == "ner":
        return _ner_key(candidate)
    return _re_key(candidate, include_types=include_types)


def _extract_tags(text: str, tag: str) -> List[str]:
    """Extract all values for a structured tag such as [SUPPORTED]."""
    return [
        m.group(1).strip()
        for m in re.finditer(
            rf'\[{re.escape(tag)}\]\s*(.*?)(?=\n\[|$)',
            text or "",
            re.IGNORECASE | re.DOTALL,
        )
    ]


def _extract_first_tag(text: str, tag: str, default: str = "") -> str:
    values = _extract_tags(text, tag)
    return values[0] if values else default


def _replace_or_append_tag(block: str, tag: str, value: str) -> str:
    """Replace the first tag value in a block, or append it if absent."""
    pattern = rf'\[{re.escape(tag)}\]\s*(.*?)(?=\n\[|$)'
    repl = f'[{tag}] {value}'
    if re.search(pattern, block, flags=re.IGNORECASE | re.DOTALL):
        return re.sub(pattern, repl, block, count=1, flags=re.IGNORECASE | re.DOTALL)
    sep = "" if block.endswith("\n") else "\n"
    return f"{block}{sep}{repl}"


def _split_verification_blocks(verification: str, task_type: str) -> List[str]:
    """Split LLM verifier output into candidate-level blocks."""
    if not verification:
        return []
    if task_type == "ner":
        blocks = re.split(r'(?=\[ENTITY\])', verification)
        return [b.strip() for b in blocks if b.strip() and re.search(r'\[ENTITY\]', b, re.IGNORECASE)]
    blocks = re.split(r'(?=\[HEAD\])', verification)
    return [b.strip() for b in blocks if b.strip() and re.search(r'\[HEAD\]', b, re.IGNORECASE)]


def _block_key(block: str, task_type: str, include_types: bool = True) -> Optional[Tuple[str, ...]]:
    """Return the canonical key represented by a verification block."""
    if task_type == "ner":
        ent = _extract_first_tag(block, "ENTITY")
        typ = _extract_first_tag(block, "TYPE")
        if not ent or not typ:
            return None
        return _ner_key({"text": ent, "label": typ})

    head_raw = _extract_first_tag(block, "HEAD")
    rel = _extract_first_tag(block, "RELATION")
    tail_raw = _extract_first_tag(block, "TAIL")
    if not head_raw or not rel or not tail_raw:
        return None

    head_text, head_type = _parse_typed_span_for_verify(head_raw)
    tail_text, tail_type = _parse_typed_span_for_verify(tail_raw)

    return _re_key(
        {
            "head": head_text,
            "head_type": head_type,
            "label": rel,
            "tail": tail_text,
            "tail_type": tail_type,
        },
        include_types=include_types,
    )


def _block_matches_candidate(block: str, candidate: Dict[str, Any], task_type: str) -> bool:
    """Robust block-to-candidate matching.

    Matching rules:
    - NER: text + type must both match.
    - RE: head + relation + tail must match; types are checked when both sides
      provide them. We do not relax to head-only matching.
    """
    if task_type == "ner":
        return _block_key(block, "ner") == _candidate_key(candidate, "ner")

    block_relaxed = _block_key(block, "re", include_types=False)
    cand_relaxed = _candidate_key(candidate, "re", include_types=False)
    if block_relaxed != cand_relaxed:
        return False

    # If both block and candidate provide types, require them to agree.
    block_strict = _block_key(block, "re", include_types=True)
    cand_strict = _candidate_key(candidate, "re", include_types=True)
    if block_strict is None:
        return True

    block_head_type = block_strict[1]
    block_tail_type = block_strict[4]
    cand_head_type = cand_strict[1]
    cand_tail_type = cand_strict[4]

    if block_head_type and cand_head_type and block_head_type != cand_head_type:
        return False
    if block_tail_type and cand_tail_type and block_tail_type != cand_tail_type:
        return False
    return True


def _find_matching_block(
    blocks: List[str],
    candidate: Dict[str, Any],
    task_type: str,
    matched_indices: Optional[Set[int]] = None,
) -> Tuple[Optional[int], Optional[str]]:
    """Find the first unmatched verification block that corresponds to candidate."""
    matched_indices = matched_indices or set()
    for j, block in enumerate(blocks):
        if j in matched_indices:
            continue
        if _block_matches_candidate(block, candidate, task_type):
            return j, block
    return None, None


def _negative_error_type(negative_type: str) -> str:
    """Map negative generation strategy to verifier error_type."""
    return {
        "wrong_type": "wrong_type",
        "wrong_boundary": "wrong_boundary",
        "wrong_relation": "wrong_relation",
        "schema_violation": "schema_violation",
        "schema_unseen": "schema_violation",
        "schema_invalid_label": "schema_violation",
        "schema_valid_hard": "unsupported",
        "schema_valid_unsupported": "unsupported",
        "rare_schema_valid": "unsupported",
        "head_tail_swap": "wrong_relation",
        "cross_entity": "unsupported",
        "false_positive": "unsupported",
        "hallucinated": "hallucinated",
    }.get(str(negative_type or "").strip(), "unsupported")


def _schema_for_status(
    schema: Optional[Dict[str, Any]] = None,
    entity_types: Optional[Set[str]] = None,
    relation_types: Optional[Set[str]] = None,
    relation_constraints: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a schema object for get_schema_status() from either full schema or legacy pieces."""
    if schema:
        return schema
    return {
        "entity_types": set(entity_types or DEFAULT_ENTITY_TYPES),
        "relation_types": set(relation_types or DEFAULT_RELATION_TYPES),
        "relation_constraints": relation_constraints or DEFAULT_RELATION_CONSTRAINTS,
    }


def _is_positive_schema_status(status: str) -> bool:
    """Statuses that can be used as schema-valid hard negatives."""
    return str(status or "").lower() in {"core", "observed", "rare", "prior", "label_only"}


def _relation_status(candidate: Dict[str, Any], schema: Dict[str, Any]) -> str:
    return get_schema_status(
        candidate.get("head_type", ""),
        candidate.get("label", ""),
        candidate.get("tail_type", ""),
        schema,
    )


def _candidate_to_string(candidate: Dict[str, Any], task_type: str) -> str:
    if task_type == "ner":
        return f"[E] {candidate.get('text', '')} [T] {candidate.get('label', '')}"
    return (
        f"[H] {candidate.get('head', '')} [T] {candidate.get('head_type', '')} "
        f"[R] {candidate.get('label', '')} [O] {candidate.get('tail', '')} "
        f"[T] {candidate.get('tail_type', '')}"
    )


def _pick_positive_for_negative(
    gold_items: List[Dict[str, Any]],
    negative: Dict[str, Any],
    task_type: str,
) -> Optional[Dict[str, Any]]:
    """Pick a reasonable positive candidate for a discovered false positive.

    This makes Module D candidate-level contrastive pairs directly consumable:
    positive: text + correct_candidate -> Yes
    negative: text + wrong_candidate   -> No
    """
    if not gold_items:
        return None

    if task_type == "ner":
        neg_text = _normalize_text(str(negative.get("text", "")))
        for gold in gold_items:
            if _normalize_text(str(gold.get("text", ""))) == neg_text:
                return gold
        return gold_items[0]

    neg_pair = (
        _normalize_text(str(negative.get("head", ""))),
        _normalize_text(str(negative.get("tail", ""))),
    )
    for gold in gold_items:
        gold_pair = (
            _normalize_text(str(gold.get("head", ""))),
            _normalize_text(str(gold.get("tail", ""))),
        )
        if gold_pair == neg_pair:
            return gold
    return gold_items[0]


def _verification_status_by_candidate(
    verification: str,
    candidate_meta: List[Dict[str, Any]],
    task_type: str,
) -> List[Optional[str]]:
    """Return raw verifier labels aligned to candidate_meta.

    Values are 'yes', 'no', or None when no matching block exists.
    """
    blocks = _split_verification_blocks(verification, task_type)
    statuses: List[Optional[str]] = []
    matched_indices: Set[int] = set()

    for meta in candidate_meta or []:
        cand = meta.get("candidate", {})
        idx, block = _find_matching_block(blocks, cand, task_type, matched_indices)
        if block is None or idx is None:
            statuses.append(None)
            continue
        matched_indices.add(idx)
        supp = _extract_first_tag(block, "SUPPORTED")
        statuses.append(supp.strip().lower() if supp else None)

    return statuses


def _compute_verification_consistency(
    verification: str,
    candidate_meta: List[Dict[str, Any]],
    task_type: str,
) -> bool:
    """Check whether raw verification agrees with expected labels."""
    if not candidate_meta:
        supported_tags = re.findall(r'\[SUPPORTED\]\s*(Yes|No)', verification or "", re.IGNORECASE)
        return bool(supported_tags) and all(t.lower() == "yes" for t in supported_tags)

    statuses = _verification_status_by_candidate(verification, candidate_meta, task_type)
    if len(statuses) != len(candidate_meta):
        return False

    for meta, actual in zip(candidate_meta, statuses):
        if actual is None:
            return False
        expected = meta.get("expected", "yes").strip().lower()
        if actual != expected:
            return False
    return True


def _build_teacher_names(teachers: List[Any]) -> List[str]:
    names = []
    for i, teacher in enumerate(teachers or []):
        cfg = getattr(teacher, "cfg", None)
        names.append(getattr(cfg, "name", f"teacher_{i}") if cfg else f"teacher_{i}")
    return names


def _str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"yes", "true", "t", "1", "y"}:
        return True
    if value in {"no", "false", "f", "0", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {value}")




# ============================================================
# Module A: Schema-aware Evidence Generation
# ============================================================

def generate_schema_evidence(
    client: TeacherClient,
    sample: Dict,
    task_type: str,
    schema: dict = None,
) -> str:
    """Generate IE-specific structured evidence for a sample.

    Uses SCHEMA_EVIDENCE_PROMPTS instead of generic CoT rationale.
    Evidence focuses on: span boundaries, triggers, schema validity.
    Schema is dynamically injected from configs/schema.yaml.
    """
    text = sample["text"]
    # Use task-specific linearization to match prompt format
    if task_type == "ner":
        linearized = linearize_entities(sample.get("entities", []))
    else:
        linearized = linearize_relations(sample.get("relations", []))

    # Build format kwargs with schema injection
    fmt_kwargs = {"text": text, "linearized": linearized}
    if schema:
        if task_type == "ner":
            fmt_kwargs["entity_types_description"] = format_entity_types(schema)
        else:
            fmt_kwargs["schema_description"] = format_relation_schema(schema)
            fmt_kwargs["entity_types_flat"] = ", ".join(sorted(schema.get("entity_types", set())))
    else:
        # Fallback defaults
        if task_type == "ner":
            fmt_kwargs["entity_types_description"] = "CROP, VAR, TRT, GST, GENE, QTL, MRK, CHR, BM, CROSS, ABS, BIS"
        else:
            fmt_kwargs["schema_description"] = "CON, USE, HAS, AFF, OCI, LOI"
            fmt_kwargs["entity_types_flat"] = "CROP, VAR, TRT, GST, GENE, QTL, MRK, CHR, BM, CROSS, ABS, BIS"

    prompt = SCHEMA_EVIDENCE_PROMPTS[task_type].format(**fmt_kwargs)
    return client.generate(prompt)


# ============================================================
# Module B: Bidirectional Verification (Discriminative)
# ============================================================

def _fix_verification_for_negatives(verification: str, candidate_meta: List[Dict], task_type: str) -> str:
    """Correct only one class of verifier error: negative candidate marked Yes.

    The old implementation matched NER negatives by entity text and RE negatives
    by head text, which can accidentally flip gold candidates to No. This version
    uses candidate-level keys:
      - NER: text + label
      - RE: head + relation + tail, with type checking when available
    """
    if not verification or not candidate_meta:
        return verification or ""

    blocks = _split_verification_blocks(verification, task_type)
    if not blocks:
        return verification

    negative_meta = [
        meta for meta in candidate_meta
        if meta.get("expected", "yes").strip().lower() == "no"
    ]

    for meta in negative_meta:
        cand = meta.get("candidate", {})
        idx, block = _find_matching_block(blocks, cand, task_type)
        if block is None or idx is None:
            continue

        supported = _extract_first_tag(block, "SUPPORTED")
        if supported.strip().lower() != "yes":
            continue

        err = _negative_error_type(meta.get("negative_type", cand.get("negative_type", "")))
        block = _replace_or_append_tag(block, "SUPPORTED", "No")
        evidence = _extract_first_tag(block, "EVIDENCE")
        if not evidence or evidence.strip().lower() in {"not found", "none", "n/a"}:
            block = _replace_or_append_tag(block, "EVIDENCE", "not supported")
        block = _replace_or_append_tag(block, "ERROR_TYPE", err)
        blocks[idx] = block

    return "\n".join(blocks)


def verify_candidates(
    client: TeacherClient,
    sample: Dict,
    task_type: str,
    candidates: str,
    candidate_meta: List[Dict] = None,
    schema: dict = None,
) -> Dict[str, Any]:
    """Discriminative verification: check whether candidates are supported.

    The returned is_consistent is based on raw verifier output after correcting
    only negative-candidate false positives. Gold false negatives remain
    inconsistent instead of being silently swallowed.
    """
    if candidate_meta is not None and len(candidate_meta) == 0:
        return {"verification_text": "", "is_consistent": False}

    text = sample["text"]

    fmt_kwargs = {"text": text, "candidates": candidates}
    if schema and task_type == "re":
        fmt_kwargs["schema_description"] = format_relation_schema(schema)
    elif task_type == "re":
        fmt_kwargs["schema_description"] = "CON, USE, HAS, AFF, OCI, LOI"

    prompt = VERIFICATION_PROMPTS[task_type].format(**fmt_kwargs)
    verification = client.generate(prompt)

    if candidate_meta:
        is_consistent = _compute_verification_consistency(verification, candidate_meta, task_type)
        if not is_consistent:
            fixed = _fix_verification_for_negatives(verification, candidate_meta, task_type)
            fixed_consistent = _compute_verification_consistency(fixed, candidate_meta, task_type)
            verification = fixed
            is_consistent = fixed_consistent
    else:
        supported_tags = re.findall(r'\[SUPPORTED\]\s*(Yes|No)', verification or "", re.IGNORECASE)
        has_unsupported = any(t.lower() == "no" for t in supported_tags)
        is_consistent = bool(supported_tags) and not has_unsupported

    return {
        "verification_text": verification,
        "is_consistent": is_consistent,
    }


def generate_candidate_negatives_ner(
    sample: Dict,
    entity_types: set = None,
) -> Tuple[str, List[Dict]]:
    """Generate candidate NER annotations including wrong candidates.

    Gold candidates are expected=Yes. Negative candidates are expected=No.
    """
    all_types = set(entity_types or DEFAULT_ENTITY_TYPES)
    entities = sample.get("entities", [])
    if not entities:
        return "", []

    candidates: List[Dict[str, Any]] = []
    meta: List[Dict[str, Any]] = []

    for e in entities:
        candidates.append(e)
        meta.append({"expected": "yes", "is_negative": False, "candidate": e})

    # Add 1-2 wrong candidates.
    num_wrong = min(2, len(entities))
    for entity in random.sample(entities, num_wrong):
        strategies = ["wrong_type"]
        if len(str(sample.get("text", "")).split()) > 4:
            strategies.append("wrong_boundary")
        strategy = random.choice(strategies)

        if strategy == "wrong_type":
            wrong_types = list(all_types - {entity.get("label")})
            if not wrong_types:
                continue
            wrong_type = random.choice(wrong_types)
            wrong_candidate = {
                "text": entity.get("text", ""),
                "label": wrong_type,
                "is_negative": True,
                "negative_type": "wrong_type",
            }
        else:
            words = str(sample.get("text", "")).split()
            gold_texts = {_normalize_text(str(e.get("text", ""))) for e in entities}
            wrong_candidate = None
            for _ in range(8):
                start = random.randint(0, max(0, len(words) - 2))
                span_len = random.randint(1, min(3, len(words) - start))
                fake_text = " ".join(words[start:start + span_len])
                if fake_text and _normalize_text(fake_text) not in gold_texts:
                    wrong_candidate = {
                        "text": fake_text,
                        "label": entity.get("label", ""),
                        "is_negative": True,
                        "negative_type": "wrong_boundary",
                    }
                    break
            if wrong_candidate is None:
                continue

        candidates.append(wrong_candidate)
        meta.append({
            "expected": "no",
            "is_negative": True,
            "negative_type": wrong_candidate["negative_type"],
            "candidate": wrong_candidate,
        })

    indices = list(range(len(candidates)))
    random.shuffle(indices)
    candidates = [candidates[i] for i in indices]
    meta = [meta[i] for i in indices]

    text = "\n".join(_candidate_to_string(c, "ner") for c in candidates)
    return text, meta


def generate_candidate_negatives_re(
    sample: Dict,
    entity_types: set = None,
    relation_types: set = None,
    relation_constraints: dict = None,
    schema: dict = None,
) -> Tuple[str, List[Dict]]:
    """Generate candidate RE triples including wrong candidates.

    Uses frequency-aware schema status: core/observed/rare are treated as
    schema-valid priors; unseen/invalid labels are schema-invalid negatives.
    """
    all_rel_types = set(relation_types or DEFAULT_RELATION_TYPES)
    relations = sample.get("relations", [])
    entities = sample.get("entities", [])
    if not relations or not entities:
        return "", []

    schema_obj = _schema_for_status(schema, entity_types, all_rel_types, relation_constraints)
    candidates: List[Dict[str, Any]] = []
    meta: List[Dict[str, Any]] = []

    for r in relations:
        candidates.append(r)
        meta.append({"expected": "yes", "is_negative": False, "candidate": r})

    num_wrong = min(2, len(relations))
    for rel in random.sample(relations, num_wrong):
        strategies = ["wrong_relation", "schema_violation"]
        strategy = random.choice(strategies)

        if strategy == "wrong_relation":
            # Prefer a different relation label that is still schema-valid for the
            # same entity pair. This creates schema-valid-but-unsupported negatives,
            # which are more useful than simply invalid triples.
            valid_wrong_rels = []
            for r_label in all_rel_types - {rel.get("label")}:
                status = get_schema_status(rel.get("head_type", ""), r_label, rel.get("tail_type", ""), schema_obj)
                if _is_positive_schema_status(status):
                    valid_wrong_rels.append((r_label, status))
            pool = valid_wrong_rels or [(r_label, "unseen") for r_label in all_rel_types - {rel.get("label")}]
            if not pool:
                continue
            wrong_rel, status = random.choice(pool)
            neg_type = "schema_valid_unsupported" if _is_positive_schema_status(status) else "wrong_relation"
            wrong_candidate = {
                "head": rel.get("head", ""), "head_type": rel.get("head_type", ""),
                "label": wrong_rel,
                "tail": rel.get("tail", ""), "tail_type": rel.get("tail_type", ""),
                "schema_status": status,
                "is_negative": True, "negative_type": neg_type,
            }
        else:
            # Schema-unseen negative: legal labels but an unobserved/impossible
            # type-relation-type combination under the schema prior.
            wrong_candidate = None
            rel_pool = list(all_rel_types)
            random.shuffle(rel_pool)
            for r_label in rel_pool:
                status = get_schema_status(rel.get("head_type", ""), r_label, rel.get("tail_type", ""), schema_obj)
                if status in {"unseen", "invalid_entity", "invalid_relation"}:
                    wrong_candidate = {
                        "head": rel.get("head", ""), "head_type": rel.get("head_type", ""),
                        "label": r_label,
                        "tail": rel.get("tail", ""), "tail_type": rel.get("tail_type", ""),
                        "schema_status": status,
                        "is_negative": True, "negative_type": "schema_unseen" if status == "unseen" else "schema_invalid_label",
                    }
                    break
            if wrong_candidate is None:
                continue

        candidates.append(wrong_candidate)
        meta.append({
            "expected": "no",
            "is_negative": True,
            "negative_type": wrong_candidate["negative_type"],
            "candidate": wrong_candidate,
        })

    indices = list(range(len(candidates)))
    random.shuffle(indices)
    candidates = [candidates[i] for i in indices]
    meta = [meta[i] for i in indices]

    text = "\n".join(_candidate_to_string(c, "re") for c in candidates)
    return text, meta


def generate_discovered_candidates(
    client: TeacherClient,
    sample: Dict,
    task_type: str,
    schema: dict = None,
) -> Tuple[str, List[Dict]]:
    """Generate candidates from text + schema WITHOUT gold labels (Module C/D).

    Uses CANDIDATE_DISCOVERY_PROMPTS: LLM extracts entities/relations from text
    independently. Discovered candidates that don't match gold become false-positive
    hard negatives for Module D contrastive learning.
    """
    text = sample["text"]

    fmt_kwargs = {"text": text}
    if schema:
        if task_type == "ner":
            fmt_kwargs["entity_types_description"] = format_entity_types(schema)
        else:
            fmt_kwargs["schema_description"] = format_relation_schema(schema)
            fmt_kwargs["entity_types_flat"] = ", ".join(sorted(schema.get("entity_types", set())))
    else:
        if task_type == "ner":
            fmt_kwargs["entity_types_description"] = "CROP, VAR, TRT, GST, GENE, QTL, MRK, CHR, BM, CROSS, ABS, BIS"
        else:
            fmt_kwargs["schema_description"] = "CON, USE, HAS, AFF, OCI, LOI"
            fmt_kwargs["entity_types_flat"] = "CROP, VAR, TRT, GST, GENE, QTL, MRK, CHR, BM, CROSS, ABS, BIS"

    prompt = CANDIDATE_DISCOVERY_PROMPTS[task_type].format(**fmt_kwargs)
    try:
        response = client.generate(prompt)
    except Exception as e:
        logger.warning(f"Discovery generation failed: {e}")
        return "", []

    # Parse discovered candidates
    if task_type == "ner":
        discovered = parse_evidence_entities(response)
    else:
        discovered = parse_evidence_relations(response)

    return response, discovered


def find_false_positive_negatives(
    discovered: List[Dict],
    gold: List[Dict],
    task_type: str,
) -> List[Dict]:
    """Find discovered candidates that don't match gold labels.

    These false positives are strong hard negatives for Module D:
    the LLM thought they existed but they're wrong.
    """
    if not discovered or not gold:
        return []

    negatives = []

    if task_type == "ner":
        gold_keys = {(_normalize_text(e["text"]), e["label"]) for e in gold}
        gold_texts = {_normalize_text(e["text"]) for e in gold}
        for d in discovered:
            key = (_normalize_text(d["text"]), d.get("label", ""))
            text_key = _normalize_text(d["text"])
            if key not in gold_keys:
                # BM has been widened to include genetic/statistical analysis
                # methods. Such discovered spans may be valid but unlabeled in
                # gold; do NOT train them as discovery_false_positive negatives.
                if _is_bm_analysis_method_candidate(d):
                    logger.info(
                        "Skip valid-but-unlabeled BM analysis method from false positives: %s",
                        d.get("text", ""),
                    )
                    continue

                negatives.append({
                    "text": d["text"],
                    "label": d.get("label", ""),
                    "negative_type": "false_positive" if text_key in gold_texts else "hallucinated",
                    "source": "discovery",
                })
    else:
        gold_keys = {
            (_normalize_text(r["head"]), r.get("label", ""), _normalize_text(r["tail"]))
            for r in gold
        }
        for d in discovered:
            key = (_normalize_text(d["head"]), d.get("label", ""), _normalize_text(d["tail"]))
            if key not in gold_keys:
                negatives.append({
                    "head": d.get("head", ""), "head_type": d.get("head_type", ""),
                    "label": d.get("label", ""),
                    "tail": d.get("tail", ""), "tail_type": d.get("tail_type", ""),
                    "negative_type": "false_positive",
                    "source": "discovery",
                })

    return negatives


# ============================================================
# Hard Negative Generation (Schema-aware)
# ============================================================

def generate_schema_hard_negatives_ner(
    sample: Dict,
    client: TeacherClient,
    entity_types: set = None,
) -> List[Dict]:
    """Generate schema-aware hard negatives for NER.

    Each hard negative explicitly stores the wrong candidate and pre-built
    verify_input/verify_target. Does NOT copy gold entities to avoid
    training gold as unsupported.
    """
    all_types = entity_types or set(DEFAULT_ENTITY_TYPES)
    entities = sample.get("entities", [])
    if not entities:
        return []

    negatives = []
    selected = random.sample(entities, min(1, len(entities)))

    for entity in selected:
        wrong_types = list(all_types - {entity["label"]})
        wrong_type = random.choice(wrong_types)

        correct_answer = linearize_entities(entities)
        prompt = HARD_NEGATIVE_SCHEMA_PROMPTS["ner"].format(
            text=sample["text"],
            entity_text=entity["text"],
            entity_type=wrong_type,
            correct_answer=correct_answer,
        )

        try:
            explanation = client.generate(prompt)
            wrong_candidate = {"text": entity["text"], "label": wrong_type}
            neg = {
                "text": sample["text"],
                "task_type": "ner",
                "forward_reasoning": explanation,
                "negative_candidate": wrong_candidate,
                "negative_type": "wrong_type",
                "is_hard_negative": True,
                "is_consistent": False,
                "verify_input": f"text: {sample['text']}\n[CANDIDATE] [E] {entity['text']} [T] {wrong_type}",
                "verify_target": f"[SUPPORTED] No [EVIDENCE] not supported [ERROR_TYPE] wrong_type",
            }
            negatives.append(neg)
        except Exception as e:
            logger.warning(f"Failed to generate hard negative: {e}")

    return negatives


def generate_schema_hard_negatives_re(
    sample: Dict,
    client: TeacherClient,
    entity_types: set = None,
    relation_types: set = None,
    relation_constraints: dict = None,
    schema: dict = None,
) -> List[Dict]:
    """Generate schema-aware hard negatives for RE.

    Multiple strategies for diversity:
    1. Schema-valid wrong relation: same entity pair, different valid relation
    2. Head/tail swap: reverse the relation direction
    3. Cross-entity pair: mix head from one relation with tail from another
    """
    all_rel_types = set(relation_types or DEFAULT_RELATION_TYPES)
    schema_obj = _schema_for_status(schema, entity_types, all_rel_types, relation_constraints)
    relations = sample.get("relations", [])
    entities = sample.get("entities", [])
    if not relations or not entities:
        return []

    negatives = []
    # Sample up to 2 relations for diversity
    sampled_rels = random.sample(relations, min(2, len(relations)))

    for rel in sampled_rels:
        strategy = random.choice(["wrong_relation", "head_tail_swap", "cross_entity"])

        if strategy == "wrong_relation":
            # Strategy 1: same entity pair, different valid relation
            valid_wrong_rels = [
                (r, get_schema_status(rel["head_type"], r, rel["tail_type"], schema_obj))
                for r in all_rel_types - {rel["label"]}
            ]
            valid_wrong_rels = [(r, s) for r, s in valid_wrong_rels if _is_positive_schema_status(s)]
            if not valid_wrong_rels:
                continue
            wrong_rel, wrong_status = random.choice(valid_wrong_rels)
            wrong_candidate = {
                "head": rel["head"], "head_type": rel["head_type"],
                "label": wrong_rel,
                "tail": rel["tail"], "tail_type": rel["tail_type"],
                "schema_status": wrong_status,
            }
            neg_type = "rare_schema_valid" if wrong_status == "rare" else "schema_valid_hard"

        elif strategy == "head_tail_swap":
            # Strategy 2: reverse direction — check if tail_type-rel-head_type is valid
            swap_status = get_schema_status(rel["tail_type"], rel["label"], rel["head_type"], schema_obj)
            if _is_positive_schema_status(swap_status):
                wrong_candidate = {
                    "head": rel["tail"], "head_type": rel["tail_type"],
                    "label": rel["label"],
                    "tail": rel["head"], "tail_type": rel["head_type"],
                    "schema_status": swap_status,
                }
                wrong_rel = rel["label"]
                neg_type = "head_tail_swap"
            else:
                # Swap + different relation
                swap_valid = [
                    (r, get_schema_status(rel["tail_type"], r, rel["head_type"], schema_obj))
                    for r in all_rel_types
                ]
                swap_valid = [(r, s) for r, s in swap_valid if _is_positive_schema_status(s)]
                if not swap_valid:
                    continue
                wrong_rel, swap_status = random.choice(swap_valid)
                wrong_candidate = {
                    "head": rel["tail"], "head_type": rel["tail_type"],
                    "label": wrong_rel,
                    "tail": rel["head"], "tail_type": rel["head_type"],
                }
                neg_type = "head_tail_swap"

        else:
            # Strategy 3: cross-entity — head from one relation, tail from another
            other_rels = [r for r in relations if r != rel]
            if not other_rels:
                continue
            other = random.choice(other_rels)
            # Pick a valid relation for this cross pair
            cross_valid = [
                (r, get_schema_status(rel["head_type"], r, other["tail_type"], schema_obj))
                for r in all_rel_types
            ]
            cross_valid = [(r, s) for r, s in cross_valid if _is_positive_schema_status(s)]
            if not cross_valid:
                continue
            wrong_rel, cross_status = random.choice(cross_valid)
            wrong_candidate = {
                "head": rel["head"], "head_type": rel["head_type"],
                "label": wrong_rel,
                "tail": other["tail"], "tail_type": other["tail_type"],
                "schema_status": cross_status,
            }
            neg_type = "cross_entity"

        correct_answer = linearize_relations(relations)
        prompt = HARD_NEGATIVE_SCHEMA_PROMPTS["re"].format(
            text=sample["text"],
            head=wrong_candidate["head"], head_type=wrong_candidate["head_type"],
            relation=wrong_candidate["label"],
            tail=wrong_candidate["tail"], tail_type=wrong_candidate["tail_type"],
            correct_answer=correct_answer,
        )

        try:
            explanation = client.generate(prompt)
            neg = {
                "text": sample["text"],
                "task_type": "re",
                "forward_reasoning": explanation,
                "negative_candidate": wrong_candidate,
                "negative_type": neg_type,
                "is_hard_negative": True,
                "is_consistent": False,
                "verify_input": (
                    f"text: {sample['text']}\n[CANDIDATE] [H] {wrong_candidate['head']} [T] {wrong_candidate['head_type']} "
                    f"[R] {wrong_candidate['label']} [O] {wrong_candidate['tail']} [T] {wrong_candidate['tail_type']}"
                ),
                "verify_target": f"[SUPPORTED] No [EVIDENCE] not supported [ERROR_TYPE] {_negative_error_type(neg_type)}",
            }
            negatives.append(neg)
        except Exception as e:
            logger.warning(f"Failed to generate hard negative: {e}")

    return negatives


# ============================================================
# Multi-teacher Candidate Generation (Module C foundation)
# ============================================================

def generate_multi_teacher_candidates(
    clients: List[TeacherClient],
    sample: Dict,
    task_type: str,
    num_candidates: int = 3,
    temperatures: Optional[List[float]] = None,
    schema: dict = None,
) -> List[str]:
    """DEPRECATED: Use augment_one_task_with_multi_teachers() instead.

    Old multi-teacher evidence sampling. The main pipeline now uses
    augment_one_task_with_multi_teachers() which handles evidence,
    verification, purification, and contrastive candidates together.
    """
    if temperatures is None:
        temperatures = [0.6, 1.0]  # default: lower and higher temperature for diversity

    candidates = []
    for i, client in enumerate(clients[:num_candidates]):
        try:
            temp = temperatures[i] if i < len(temperatures) else 0.8
            evidence = generate_schema_evidence(client, sample, task_type, schema=schema)
            candidates.append(evidence)
        except Exception as e:
            logger.warning(f"Teacher generation failed: {e}")
    return candidates



# ============================================================
# Adapted Trainable Output Normalization
# ============================================================

ADAPTED_VALID_ENTITY_TYPES = set(DEFAULT_ENTITY_TYPES)
ADAPTED_VALID_REL_TYPES = set(DEFAULT_RELATION_TYPES)
ADAPTED_TYPED_SPAN_RE = re.compile(r"^(.*?)\s*\(\s*\[(?:T|TYPE)\]\s*([A-Z]+)\s*\)\s*$")
ADAPTED_SPACE_RE = re.compile(r"\s+")


def _adapt_norm_space(value: Any) -> str:
    return ADAPTED_SPACE_RE.sub(" ", str(value or "")).strip()


def _adapt_clean_typed_span(value: Any) -> Tuple[str, str]:
    """Remove parser artifacts such as 'NaCl ([T] ABS)' from candidate spans."""
    value = _adapt_norm_space(value)
    m = ADAPTED_TYPED_SPAN_RE.match(value)
    if m:
        return _adapt_norm_space(m.group(1)), _adapt_norm_space(m.group(2))
    return value, ""


def _adapt_find_all(text: str, span: str) -> List[int]:
    if not span:
        return []
    out, start = [], 0
    while True:
        idx = text.find(span, start)
        if idx < 0:
            break
        out.append(idx)
        start = idx + max(1, len(span))
    return out


def _adapt_make_id(text: str, task_type: str) -> str:
    import hashlib
    return hashlib.sha1(f"{task_type}\t{text}".encode("utf-8")).hexdigest()[:16]


def _adapt_is_supported_target(target: str, fallback: Optional[bool] = None) -> bool:
    target = str(target or "")
    if re.search(r"\[SUPPORTED\]\s*Yes", target, flags=re.I):
        return True
    if re.search(r"\[SUPPORTED\]\s*No", target, flags=re.I):
        return False
    return bool(fallback)


def _adapt_negative_error_type(negative_type: str) -> str:
    return _negative_error_type(negative_type)


def _adapt_positive_evidence(text: str, candidate: Dict[str, Any], task_type: str) -> str:
    return _positive_evidence_fallback(text, candidate, task_type)


def _adapt_normalize_entity(
    text: str,
    ent: Dict[str, Any],
    *,
    require_valid_label: bool = True,
    preferred_start: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    span, inferred_type = _adapt_clean_typed_span(ent.get("text", ""))
    label = _adapt_norm_space(ent.get("label") or ent.get("type") or inferred_type)
    if require_valid_label and label not in ADAPTED_VALID_ENTITY_TYPES:
        return None
    if not span:
        return None

    start, end = ent.get("start"), ent.get("end")
    try:
        start = int(start) if start is not None else preferred_start
        end = int(end) if end is not None else None
    except Exception:
        start, end = preferred_start, None

    if start is not None and end is not None and 0 <= start <= end <= len(text) and text[start:end] == span:
        return {"start": start, "end": end, "text": span, "label": label}

    hits = _adapt_find_all(text, span)
    if not hits:
        return None
    if preferred_start is not None and preferred_start in hits:
        start = preferred_start
    else:
        start = hits[0]
    return {"start": start, "end": start + len(span), "text": span, "label": label}


def _adapt_entity_key(ent: Dict[str, Any], with_offset: bool = True) -> Tuple[Any, ...]:
    if with_offset and ent.get("start") is not None and ent.get("end") is not None:
        return (ent.get("start"), ent.get("end"), ent.get("label"), ent.get("text"))
    return (_normalize_text(ent.get("text", "")), _normalize_label(ent.get("label", "")))


def _adapt_dedupe_entities(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for ent in entities or []:
        key = _adapt_entity_key(ent, with_offset=True)
        if key not in seen:
            seen.add(key)
            out.append(ent)
    out.sort(key=lambda x: (x.get("start", 10**9), x.get("end", 10**9), x.get("label", ""), x.get("text", "")))
    return out


def _adapt_find_entity_offset(
    text: str,
    span: str,
    label: str,
    entities: List[Dict[str, Any]],
    preferred_start: Optional[int] = None,
) -> Optional[Tuple[int, int]]:
    matches = [e for e in entities if e.get("text") == span and e.get("label") == label]
    if preferred_start is not None:
        for ent in matches:
            if ent.get("start") == preferred_start:
                return int(ent["start"]), int(ent["end"])
    if matches:
        ent = matches[0]
        return int(ent["start"]), int(ent["end"])
    hits = _adapt_find_all(text, span)
    if hits:
        return hits[0], hits[0] + len(span)
    return None


def _adapt_normalize_relation(
    text: str,
    rel: Dict[str, Any],
    entities: List[Dict[str, Any]],
    *,
    require_valid_labels: bool = True,
) -> Optional[Dict[str, Any]]:
    head, inferred_head_type = _adapt_clean_typed_span(rel.get("head", ""))
    tail, inferred_tail_type = _adapt_clean_typed_span(rel.get("tail", ""))
    head_type = _adapt_norm_space(rel.get("head_type") or inferred_head_type)
    tail_type = _adapt_norm_space(rel.get("tail_type") or inferred_tail_type)
    label = _adapt_norm_space(rel.get("label") or rel.get("relation"))

    if require_valid_labels:
        if head_type not in ADAPTED_VALID_ENTITY_TYPES or tail_type not in ADAPTED_VALID_ENTITY_TYPES:
            return None
        if label not in ADAPTED_VALID_REL_TYPES:
            return None
    if not head or not tail:
        return None

    def _side_offset(side: str, span: str, typ: str) -> Optional[Tuple[int, int]]:
        start, end = rel.get(f"{side}_start"), rel.get(f"{side}_end")
        try:
            start = int(start) if start is not None else None
            end = int(end) if end is not None else None
        except Exception:
            start, end = None, None
        if start is not None and end is not None and 0 <= start <= end <= len(text) and text[start:end] == span:
            return start, end
        return _adapt_find_entity_offset(text, span, typ, entities, preferred_start=start)

    h = _side_offset("head", head, head_type)
    t = _side_offset("tail", tail, tail_type)
    if h is None or t is None:
        return None

    return {
        "head": head,
        "head_start": h[0],
        "head_end": h[1],
        "head_type": head_type,
        "label": label,
        "tail": tail,
        "tail_start": t[0],
        "tail_end": t[1],
        "tail_type": tail_type,
    }


def _adapt_relation_key(rel: Dict[str, Any], with_offset: bool = True) -> Tuple[Any, ...]:
    if with_offset and rel.get("head_start") is not None and rel.get("tail_start") is not None:
        return (
            rel.get("head_start"), rel.get("head_end"), rel.get("head_type"), rel.get("label"),
            rel.get("tail_start"), rel.get("tail_end"), rel.get("tail_type"),
        )
    return (
        _normalize_text(rel.get("head", "")), _normalize_label(rel.get("head_type", "")),
        _normalize_label(rel.get("label", "")),
        _normalize_text(rel.get("tail", "")), _normalize_label(rel.get("tail_type", "")),
    )


def _adapt_dedupe_relations(relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for rel in relations or []:
        key = _adapt_relation_key(rel, with_offset=True)
        if key not in seen:
            seen.add(key)
            out.append(rel)
    out.sort(key=lambda x: (x.get("head_start", 10**9), x.get("tail_start", 10**9), x.get("label", "")))
    return out


def _adapt_make_verify_input(text: str, candidate: Dict[str, Any], task_type: str) -> str:
    return f"text: {text}\n[CANDIDATE] {_candidate_to_string(candidate, task_type)}"


def _adapt_make_verify_target(supported: bool, evidence: str = "", error_type: str = "none") -> str:
    if supported:
        return f"[SUPPORTED] Yes [EVIDENCE] {evidence or 'supported'} [ERROR_TYPE] none"
    return f"[SUPPORTED] No [EVIDENCE] not supported [ERROR_TYPE] {error_type or 'unsupported'}"


def _adapt_normalize_verify_candidate(
    text: str,
    task_type: str,
    candidate: Dict[str, Any],
    gold_entities: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if task_type == "ner":
        return _adapt_normalize_entity(text, candidate, require_valid_label=True)
    return _adapt_normalize_relation(text, candidate, gold_entities, require_valid_labels=True)


def _adapt_dedupe_verify_examples(
    record: Dict[str, Any],
    task_type: str,
    gold_entities: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    text = record.get("text", "")
    merged: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    for ex in record.get("verify_examples", []) or []:
        cand = ex.get("candidate") or {}
        supported = _adapt_is_supported_target(ex.get("verify_target", ""), ex.get("is_supported"))
        norm_cand = _adapt_normalize_verify_candidate(text, task_type, cand, gold_entities)
        if norm_cand is None:
            continue

        if supported:
            evidence = _adapt_positive_evidence(text, norm_cand, task_type)
            error_type = "none"
        else:
            evidence = "not supported"
            error_type = _adapt_negative_error_type(ex.get("negative_type") or cand.get("negative_type") or "unsupported")

        key = (task_type, supported, _candidate_key(norm_cand, task_type, include_types=True))
        teacher = ex.get("teacher") or record.get("teacher") or ""
        if key not in merged:
            merged[key] = {
                "verify_input": _adapt_make_verify_input(text, norm_cand, task_type),
                "verify_target": _adapt_make_verify_target(supported, evidence, error_type),
                "is_supported": supported,
                "is_negative": not supported,
                "negative_type": "" if supported else error_type,
                "expected": "yes" if supported else "no",
                "candidate": norm_cand,
                "matched_verification_block": bool(ex.get("matched_verification_block", False)),
                "teacher_agreement": [],
                "support_votes": 0,
                "reject_votes": 0,
            }
        if teacher and teacher not in merged[key]["teacher_agreement"]:
            merged[key]["teacher_agreement"].append(teacher)
        if supported:
            merged[key]["support_votes"] += 1
        else:
            merged[key]["reject_votes"] += 1
        merged[key]["matched_verification_block"] = merged[key]["matched_verification_block"] or bool(ex.get("matched_verification_block", False))

    return list(merged.values())


def _adapt_dedupe_contrastive_candidates(
    record: Dict[str, Any],
    task_type: str,
    gold_entities: List[Dict[str, Any]],
    gold_relations: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    text = record.get("text", "")
    gold_items = gold_entities if task_type == "ner" else gold_relations
    out, seen = [], set()

    for pair in record.get("contrastive_candidates", []) or []:
        pos = pair.get("positive") or (gold_items[0] if gold_items else None)
        neg = pair.get("negative") or {}
        if pos is None:
            continue
        norm_pos = _adapt_normalize_verify_candidate(text, task_type, pos, gold_entities)
        norm_neg = _adapt_normalize_verify_candidate(text, task_type, neg, gold_entities)
        if norm_pos is None or norm_neg is None:
            continue
        key = (
            task_type,
            _candidate_key(norm_pos, task_type, include_types=True),
            _candidate_key(norm_neg, task_type, include_types=True),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "positive": norm_pos,
            "negative": norm_neg,
            "source": pair.get("source", "discovery_false_positive"),
        })
    return out


def _adapt_infer_teacher_mode(record: Dict[str, Any]) -> str:
    names = []
    for item in record.get("teacher_outputs", []) or []:
        name = str(item.get("teacher", ""))
        if name:
            names.append(name)
    unique = sorted(set(names))
    if len(unique) == 0:
        return "hard_negative" if record.get("is_hard_negative") else "unknown"
    if len(unique) == 1:
        return "single_teacher"
    if len({re.sub(r"_sample_t[0-9.]+$", "", x) for x in unique}) == 1:
        return "multi_sample"
    return "multi_teacher"


def _adapt_record_for_training(
    record: Dict[str, Any],
    *,
    output_style: str = "legacy",
    keep_debug_fields: bool = True,
) -> Dict[str, Any]:
    """Normalize one generated augmented record before writing it to disk.

    This is intentionally conservative:
    - predict targets come from gold annotations, not teacher outputs;
    - inconsistent positive samples keep predict supervision but lose evidence loss;
    - hard negatives are verify-only;
    - NER and RE targets are task-isolated;
    - candidate-level verify/contrastive examples are de-duplicated.
    """
    text = record.get("text", "")
    task_type = record.get("task_type") or infer_primary_task_type(record)
    is_hard_negative = bool(record.get("is_hard_negative", False))

    gold_entities = []
    for ent in record.get("entities", []) or record.get("gold_entities", []) or []:
        norm = _adapt_normalize_entity(text, ent, require_valid_label=True)
        if norm is not None:
            gold_entities.append(norm)
    gold_entities = _adapt_dedupe_entities(gold_entities)

    gold_relations = []
    for rel in record.get("relations", []) or record.get("gold_relations", []) or []:
        norm = _adapt_normalize_relation(text, rel, gold_entities, require_valid_labels=True)
        if norm is not None:
            gold_relations.append(norm)
    gold_relations = _adapt_dedupe_relations(gold_relations)

    loss_weights = {
        "predict": 0.0 if is_hard_negative else 1.0,
        "evidence": 0.0 if is_hard_negative or not record.get("is_consistent", False) else 1.0,
        "verify": 1.0,
        "contrastive": 1.0 if not is_hard_negative else 0.0,
    }

    if is_hard_negative:
        verify_examples = []
        if record.get("verify_input") and record.get("verify_target"):
            verify_examples.append({
                "verify_input": record["verify_input"],
                "verify_target": record["verify_target"],
                "is_supported": False,
                "is_negative": True,
                "negative_type": record.get("negative_type", "unsupported"),
                "expected": "no",
                "candidate": record.get("negative_candidate", {}),
                "matched_verification_block": True,
            })
        evidence_target = ""
        target_entities, target_relations = [], []
        contrastive_candidates = []
    else:
        evidence_target = record.get("purified_evidence") or record.get("forward_reasoning") or ""
        if loss_weights["evidence"] == 0.0:
            # Keep the raw evidence in debug fields if requested, but do not expose it
            # as trainable evidence/forward reasoning.
            evidence_target = ""
        verify_examples = _adapt_dedupe_verify_examples(record, task_type, gold_entities)
        contrastive_candidates = _adapt_dedupe_contrastive_candidates(record, task_type, gold_entities, gold_relations)
        if task_type == "ner":
            target_entities, target_relations = gold_entities, []
        else:
            target_entities, target_relations = gold_entities, gold_relations

    base = dict(record) if keep_debug_fields else {}
    base.update({
        "id": record.get("id") or record.get("sample_id") or _adapt_make_id(text, task_type),
        "text": text,
        "task_type": task_type,
        "teacher_mode": _adapt_infer_teacher_mode(record),
        "gold_entities": gold_entities,
        "gold_relations": gold_relations,
        "target_entities": target_entities,
        "target_relations": target_relations,
        "loss_weights": loss_weights,
        "train_ready": True,
        "is_hard_negative": is_hard_negative,
    })

    if output_style == "canonical":
        return {
            "id": base["id"],
            "text": text,
            "task_type": task_type,
            "teacher_mode": base["teacher_mode"],
            "is_hard_negative": is_hard_negative,
            "is_consistent": bool(record.get("is_consistent", False)),
            "gold_entities": gold_entities,
            "gold_relations": gold_relations,
            "target_entities": target_entities,
            "target_relations": target_relations,
            "evidence_target": evidence_target,
            "verify_examples": verify_examples,
            "contrastive_candidates": contrastive_candidates,
            "loss_weights": loss_weights,
            "negative_candidate": record.get("negative_candidate"),
            "negative_type": record.get("negative_type", ""),
        }

    # Legacy-compatible output: keep old field names, but make their contents safe.
    base["entities"] = gold_entities
    base["relations"] = gold_relations
    base["purified_entities"] = target_entities if task_type == "ner" else gold_entities
    base["purified_relations"] = target_relations if task_type == "re" else []
    base["purified_evidence"] = evidence_target
    base["forward_reasoning"] = evidence_target
    base["verify_examples"] = verify_examples
    base["contrastive_candidates"] = contrastive_candidates
    if is_hard_negative:
        base["purified_entities"] = []
        base["purified_relations"] = []
        base["purified_evidence"] = ""
        base["forward_reasoning"] = ""
    return base

# ============================================================
# Main Augmentation Pipeline
# ============================================================

def _build_verify_examples(
    sample: Dict,
    task_type: str,
    candidates: str,
    candidate_meta: List[Dict],
    verification_text: str,
) -> List[Dict]:
    """Parse batch verification output into per-candidate verify examples.

    Safety policy:
    - Negative candidates are forced to unsupported if the LLM marks them Yes.
    - Gold candidates are forced to supported in training targets if the LLM marks
      them No, preserving the human annotation signal. The raw
      verification_consistent flag still records that the teacher was inconsistent.
    """
    if not candidate_meta:
        return []

    text = sample.get("text", "")
    blocks = _split_verification_blocks(verification_text, task_type)
    examples: List[Dict[str, Any]] = []
    matched_indices: Set[int] = set()

    for meta in candidate_meta:
        cand = meta.get("candidate", {})
        expected = meta.get("expected", "yes").strip().lower()
        idx, block = _find_matching_block(blocks, cand, task_type, matched_indices)

        if block is not None and idx is not None:
            matched_indices.add(idx)
            supp = _extract_first_tag(block, "SUPPORTED")
            evidence = _extract_first_tag(block, "EVIDENCE")
            error_type = _extract_first_tag(block, "ERROR_TYPE")
            is_supported = supp.strip().lower() == "yes" if supp else (expected == "yes")
        else:
            evidence = ""
            error_type = "missing_verification_block"
            is_supported = (expected == "yes")

        # Gold priority: never train verifier to reject gold annotations.
        # Also sanitize contradictory verifier blocks such as:
        #   [SUPPORTED] Yes [EVIDENCE] not supported [ERROR_TYPE] wrong_type
        if expected == "yes":
            is_supported = True
            if _is_negative_evidence_text(evidence):
                evidence = _positive_evidence_fallback(text, cand, task_type)
            error_type = "none"

        # Negative priority: never train verifier to accept generated negatives.
        if expected == "no":
            is_supported = False
            if _is_negative_evidence_text(evidence) or evidence.strip().lower() not in {"not supported", "not found"}:
                evidence = "not supported"
            error_type = _negative_error_type(meta.get("negative_type", cand.get("negative_type", "")))

        if not error_type:
            error_type = "none" if is_supported else _negative_error_type(meta.get("negative_type", ""))

        verify_input = f"text: {text}\n[CANDIDATE] {_candidate_to_string(cand, task_type)}"
        verify_target = (
            f"[SUPPORTED] {'Yes' if is_supported else 'No'} "
            f"[EVIDENCE] {evidence} [ERROR_TYPE] {error_type}"
        )

        examples.append({
            "verify_input": verify_input,
            "verify_target": verify_target,
            "is_supported": is_supported,
            "is_negative": meta.get("is_negative", False),
            "negative_type": meta.get("negative_type", ""),
            "expected": meta.get("expected", "yes"),
            "candidate": cand,
            "matched_verification_block": block is not None,
        })

    return examples


def augment_one_task_with_multi_teachers(
    sample: Dict,
    task_type: str,
    teachers: list,
    schema: dict = None,
) -> Dict:
    """Multi-teacher augmentation for a single sample and task.

    Each teacher independently generates evidence and verification. Module C
    then purifies teacher outputs into consolidated supervision.
    """
    if not teachers or len(teachers) < 2:
        raise ValueError("augment_one_task_with_multi_teachers requires at least 2 teachers")

    entity_types = schema["entity_types"] if schema else set(DEFAULT_ENTITY_TYPES)
    relation_types = schema["relation_types"] if schema else set(DEFAULT_RELATION_TYPES)
    relation_constraints = schema["relation_constraints"] if schema else DEFAULT_RELATION_CONSTRAINTS

    if task_type == "ner":
        candidates, candidate_meta = generate_candidate_negatives_ner(sample, entity_types)
    else:
        candidates, candidate_meta = generate_candidate_negatives_re(
            sample, entity_types, relation_types, relation_constraints, schema=schema,
        )

    teacher_outputs = []
    teacher_names = _build_teacher_names(teachers)

    for teacher, teacher_name in zip(teachers, teacher_names):
        try:
            evidence = generate_schema_evidence(teacher, sample, task_type, schema=schema)
        except Exception as e:
            logger.warning(f"[{teacher_name}] Evidence generation failed: {e}")
            evidence = ""

        try:
            verification = verify_candidates(
                teacher, sample, task_type, candidates, candidate_meta, schema=schema
            )
        except Exception as e:
            logger.warning(f"[{teacher_name}] Verification failed: {e}")
            verification = {"verification_text": "", "is_consistent": False}

        if task_type == "ner":
            parsed_entities = parse_evidence_entities(evidence) if evidence else []
            parsed_relations = []
        else:
            parsed_entities = []
            parsed_relations = parse_evidence_relations(evidence) if evidence else []

        teacher_verify_examples = _build_verify_examples(
            sample,
            task_type,
            candidates,
            candidate_meta,
            verification.get("verification_text", ""),
        )

        teacher_info = getattr(teacher, "cfg", None)
        teacher_outputs.append({
            "teacher": teacher_name,
            "model": teacher_info.model if teacher_info else "unknown",
            "evidence": evidence,
            "verification": verification.get("verification_text", ""),
            "verification_consistent": verification.get("is_consistent", False),
            "parsed_entities": parsed_entities,
            "parsed_relations": parsed_relations,
            "verify_examples": teacher_verify_examples,
        })

    purified = purify_teacher_outputs(
        teacher_outputs=teacher_outputs,
        gold_entities=sample.get("entities", []),
        gold_relations=sample.get("relations", []),
        text=sample["text"],
        task_type=task_type,
        relation_constraints=relation_constraints,
        schema=schema,
    )

    # Module D extension: candidate discovery without gold labels.
    all_discovered: List[List[Dict[str, Any]]] = []
    for ti, teacher in enumerate(teachers):
        t_name = teacher_names[ti] if ti < len(teacher_names) else f"teacher_{ti}"
        try:
            _, discovered = generate_discovered_candidates(teacher, sample, task_type, schema=schema)
            all_discovered.append(discovered)
        except Exception as e:
            logger.warning(f"[{t_name}] Discovery failed: {e}")

    gold_items = sample.get("entities", []) if task_type == "ner" else sample.get("relations", [])
    seen_keys: Set[Tuple[str, ...]] = set()
    for discovered in all_discovered:
        fp_negatives = find_false_positive_negatives(discovered, gold_items, task_type)
        for fp in fp_negatives:
            key = _candidate_key(fp, task_type, include_types=False)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            purified.setdefault("contrastive_candidates", []).append({
                "positive": _pick_positive_for_negative(gold_items, fp, task_type),
                "negative": fp,
                "source": "discovery_false_positive",
            })

    result = dict(sample)
    result["task_type"] = task_type
    result["teacher_outputs"] = teacher_outputs
    result["purified_evidence"] = purified.get("purified_evidence", "")
    result["purified_entities"] = purified.get("purified_entities", [])
    result["purified_relations"] = purified.get("purified_relations", [])
    result["verify_examples"] = purified.get("verify_examples", [])
    result["contrastive_candidates"] = purified.get("contrastive_candidates", [])
    result["purification_report"] = purified.get("report", {})
    result["forward_reasoning"] = result["purified_evidence"]

    # Majority vote for consistency. With 2 teachers, require both? No:
    # >= ceil(n/2) accepts 1/2; use strict majority for even n to avoid noisy ties.
    num_consistent = sum(t.get("verification_consistent", False) for t in teacher_outputs)
    required = (len(teacher_outputs) // 2) + 1
    result["is_consistent"] = num_consistent >= required
    result["teacher_consistency_ratio"] = num_consistent / max(len(teacher_outputs), 1)
    result["is_hard_negative"] = False

    return result


def augment_sample_for_task(
    client,
    sample: Dict,
    task_type: str,
    multi_teacher_clients: Optional[list] = None,
    schema: dict = None,
) -> Tuple[Dict, List[Dict]]:
    """SPRD augmentation for a single sample and a single task."""
    entity_types = schema["entity_types"] if schema else set(DEFAULT_ENTITY_TYPES)
    relation_types = schema["relation_types"] if schema else set(DEFAULT_RELATION_TYPES)
    relation_constraints = schema["relation_constraints"] if schema else DEFAULT_RELATION_CONSTRAINTS

    if multi_teacher_clients and len(multi_teacher_clients) > 1:
        result = augment_one_task_with_multi_teachers(sample, task_type, multi_teacher_clients, schema)
        if task_type == "ner":
            hard_negatives = generate_schema_hard_negatives_ner(sample, client, entity_types)
        else:
            hard_negatives = generate_schema_hard_negatives_re(
                sample, client, entity_types, relation_types, relation_constraints, schema=schema
            )
        return result, hard_negatives

    schema_evidence = generate_schema_evidence(client, sample, task_type, schema=schema)

    if task_type == "ner":
        candidates, candidate_meta = generate_candidate_negatives_ner(sample, entity_types)
    else:
        candidates, candidate_meta = generate_candidate_negatives_re(
            sample, entity_types, relation_types, relation_constraints, schema=schema
        )

    verification = verify_candidates(client, sample, task_type, candidates, candidate_meta, schema=schema)
    verify_examples = _build_verify_examples(
        sample, task_type, candidates, candidate_meta, verification["verification_text"]
    )

    if task_type == "ner":
        hard_negatives = generate_schema_hard_negatives_ner(sample, client, entity_types)
        purified_entities = parse_evidence_entities(schema_evidence) if schema_evidence else []
        purified_relations = []
    else:
        hard_negatives = generate_schema_hard_negatives_re(
            sample, client, entity_types, relation_types, relation_constraints, schema=schema
        )
        purified_entities = []
        purified_relations = parse_evidence_relations(schema_evidence) if schema_evidence else []

    contrastive_candidates = []
    try:
        _, discovered = generate_discovered_candidates(client, sample, task_type, schema=schema)
        gold_items = sample.get("entities", []) if task_type == "ner" else sample.get("relations", [])
        fp_negatives = find_false_positive_negatives(discovered, gold_items, task_type)
        seen_keys: Set[Tuple[str, ...]] = set()
        for fp in fp_negatives:
            key = _candidate_key(fp, task_type, include_types=False)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            contrastive_candidates.append({
                "positive": _pick_positive_for_negative(gold_items, fp, task_type),
                "negative": fp,
                "source": "discovery_false_positive",
            })
    except Exception as e:
        logger.warning(f"Candidate discovery failed in single-teacher mode: {e}")

    result = dict(sample)
    result["task_type"] = task_type
    result["forward_reasoning"] = schema_evidence
    result["purified_evidence"] = schema_evidence
    result["purified_entities"] = purified_entities
    result["purified_relations"] = purified_relations
    result["verify_examples"] = verify_examples
    result["verification_consistent"] = verification["is_consistent"]
    result["is_consistent"] = verification["is_consistent"]
    result["is_hard_negative"] = False
    result["teacher_outputs"] = [{
        "teacher": "single",
        "model": getattr(client, "model", "unknown"),
        "evidence": schema_evidence,
        "verification": verification["verification_text"],
        "verification_consistent": verification["is_consistent"],
        "parsed_entities": purified_entities,
        "parsed_relations": purified_relations,
        "verify_examples": verify_examples,
    }]
    result["contrastive_candidates"] = contrastive_candidates
    result["purification_report"] = {
        "mode": "single_teacher",
        "num_teachers": 1,
        "verification_consistent": verification["is_consistent"],
    }

    return result, hard_negatives


def augment_sample_sprd(
    client,
    sample: Dict,
    multi_teacher_clients: Optional[list] = None,
    schema: dict = None,
) -> List[Tuple[Dict, List[Dict]]]:
    """SPRD augmentation: generate separate augmented samples for each task.

    A sample with both entities and relations produces:
    - One NER augmented sample (NER evidence + NER verification)
    - One RE augmented sample (RE evidence + RE verification)
    """
    results = []

    if sample.get("entities"):
        ner_result, ner_negs = augment_sample_for_task(
            client, sample, "ner", multi_teacher_clients, schema,
        )
        results.append((ner_result, ner_negs))

    if sample.get("relations"):
        re_result, re_negs = augment_sample_for_task(
            client, sample, "re", multi_teacher_clients, schema,
        )
        results.append((re_result, re_negs))

    if not results:
        ner_result, ner_negs = augment_sample_for_task(
            client, sample, "ner", multi_teacher_clients, schema,
        )
        results.append((ner_result, ner_negs))

    return results


def _process_one_sample(
    primary_client,
    sample: Dict,
    task_type: str,
    multi_teacher_clients,
    schema: dict,
    sample_idx: int,
) -> Tuple[Optional[Dict], List[Dict]]:
    """Process a single sample/task pair.

    Important for resume:
    if a job fails, return None instead of an empty augmented record. The caller
    will not checkpoint failed jobs, so they can be retried on the next run.
    """
    try:
        augmented, hard_negatives = augment_sample_for_task(
            primary_client,
            sample,
            task_type,
            multi_teacher_clients,
            schema=schema,
        )
        return augmented, hard_negatives
    except Exception as e:
        logger.error(f"Error processing sample {sample_idx} task={task_type}: {e}")
        return None, []


def augment_dataset_sprd(
    dataset_path: str,
    output_path: str,
    teachers: list = None,
    client: TeacherClient = None,
    resume: bool = True,
    batch_size: int = 10,
    schema: dict = None,
    num_workers: int = 4,
    clean_output: bool = True,
    output_style: str = "legacy",
    keep_debug_fields: bool = True,
):
    """SPRD augmentation pipeline for the full dataset.

    Resume is task-aware: if a text/task pair has already been produced, it is
    skipped instead of regenerating and appending duplicates.
    Uses ThreadPoolExecutor for parallel API calls (num_workers threads).
    """
    data = load_jsonl(dataset_path)
    results: List[Dict[str, Any]] = []

    if resume and os.path.exists(output_path):
        results = load_jsonl(output_path)
        logger.info(f"Loaded {len(results)} existing augmented records from {output_path}")

    existing_task_keys: Set[Tuple[str, str]] = {
        (s.get("text", ""), s.get("task_type", ""))
        for s in results
        if not s.get("is_hard_negative")
    }

    multi_teacher_clients = teachers if teachers and len(teachers) > 1 else None
    primary_client = client or (teachers[0] if teachers else None)
    if primary_client is None:
        raise ValueError("No teacher client provided")

    n_teachers = len(teachers) if teachers else 1
    logger.info(
        f"Augmentation mode: {'multi-teacher' if multi_teacher_clients else 'single-teacher'} "
        f"({n_teachers} teachers, {num_workers} parallel workers)"
    )
    if num_workers > 4:
        logger.warning(
            "num_workers=%s may trigger API rate limits; start with 2-4 unless your gateway allows more.",
            num_workers,
        )

    # Build list of pending (sample_idx, task_type) pairs
    pending_jobs = []
    skipped_count = 0
    for i, sample in enumerate(data):
        needed_tasks = []
        if sample.get("entities"):
            needed_tasks.append("ner")
        if sample.get("relations"):
            needed_tasks.append("re")
        if not needed_tasks:
            needed_tasks = ["ner"]

        pending_tasks = [
            t for t in needed_tasks
            if (sample.get("text", ""), t) not in existing_task_keys
        ]

        if not pending_tasks:
            skipped_count += 1
        else:
            for task_type in pending_tasks:
                pending_jobs.append((i, sample, task_type))

    logger.info(f"Pending jobs: {len(pending_jobs)}, skipped: {skipped_count}")
    processed_count = 0
    failed_count = 0
    num_workers = max(1, int(num_workers or 1))

    # Process in parallel batches
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit jobs in batches for periodic checkpointing
        for batch_start in range(0, len(pending_jobs), batch_size):
            batch = pending_jobs[batch_start:batch_start + batch_size]

            futures = {
                executor.submit(
                    _process_one_sample,
                    primary_client, sample, task_type,
                    multi_teacher_clients, schema, sample_idx,
                ): (sample_idx, task_type)
                for sample_idx, sample, task_type in batch
            }

            for future in as_completed(futures):
                sample_idx, task_type = futures[future]
                try:
                    augmented, hard_negatives = future.result()
                except Exception as e:
                    failed_count += 1
                    logger.error(
                        f"Worker crashed for sample {sample_idx} task={task_type}: {e}"
                    )
                    continue

                if augmented is None:
                    failed_count += 1
                    logger.warning(
                        f"Job failed and will be retried on resume: "
                        f"sample={sample_idx}, task={task_type}"
                    )
                    continue

                if clean_output:
                    augmented_to_save = _adapt_record_for_training(
                        augmented,
                        output_style=output_style,
                        keep_debug_fields=keep_debug_fields,
                    )
                    hard_negatives_to_save = [
                        _adapt_record_for_training(
                            hn,
                            output_style=output_style,
                            keep_debug_fields=keep_debug_fields,
                        )
                        for hn in hard_negatives
                    ]
                else:
                    augmented_to_save = augmented
                    hard_negatives_to_save = hard_negatives

                key = (augmented_to_save.get("text", ""), augmented_to_save.get("task_type", ""))
                if key not in existing_task_keys:
                    results.append(augmented_to_save)
                    existing_task_keys.add(key)
                    results.extend(hard_negatives_to_save)
                    processed_count += 1

            # Save checkpoint after each batch
            save_augmented(results, output_path)
            logger.info(
                f"Batch done. Processed {processed_count} new task records, "
                f"failed {failed_count} jobs, "
                f"skipped {skipped_count} raw samples, "
                f"saved checkpoint ({len(results)} total records)"
            )

            if (batch_start + batch_size) % (batch_size * 10) == 0:
                for t in (teachers or [primary_client]):
                    stats = t.get_stats() if hasattr(t, "get_stats") else {}
                    logger.info(f"  {stats}")

    save_augmented(results, output_path)
    logger.info(
        f"Done. Raw samples={len(data)}, processed_task_records={processed_count}, "
        f"failed_jobs={failed_count}, skipped_raw_samples={skipped_count}, "
        f"total_records={len(results)}"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description="SPRD Multi-Teacher Augmentation Pipeline")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--teachers_config", type=str, default=None,
                        help="Path to teachers.yaml (multi-teacher mode)")
    parser.add_argument("--mode", type=str, default="single_teacher",
                        choices=["single_teacher", "multi_sample", "multi_teacher"],
                        help="Augmentation mode")
    parser.add_argument("--api_key", type=str, default=None,
                        help="API key for single-teacher CLI fallback. Prefer configs/teachers.yaml.")
    parser.add_argument("--base_url", type=str, default="https://token-plan-cn.xiaomimimo.com/v1")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of parallel workers for API calls")
    parser.add_argument("--clean_output", type=_str2bool, nargs="?", const=True, default=True,
                        help="Normalize generated records into trainable, task-isolated supervision before saving")
    parser.add_argument("--output_style", type=str, default="legacy", choices=["legacy", "canonical"],
                        help="legacy keeps original augmented fields; canonical emits compact trainable fields")
    parser.add_argument("--keep_debug_fields", type=_str2bool, nargs="?", const=True, default=True,
                        help="In legacy output, keep teacher_outputs/purification_report for debugging")
    parser.add_argument("--resume", type=_str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=str, default=None,
                        help="Schema config YAML path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    random.seed(args.seed)

    data = load_jsonl(args.dataset_path)
    schema = load_schema_from_config(args.config, data=data)
    logger.info(f"Schema: {len(schema['entity_types'])} entity types, "
                f"{len(schema['relation_types'])} relation types, "
                f"{len(schema['relation_constraints'])} relation constraints")

    teachers = None
    client = None

    # All teacher clients are loaded through src/teacher_clients.py.
    # deepseek_api.py is no longer required.
    if args.teachers_config:
        teachers = load_teacher_pool(args.teachers_config, mode=args.mode)

        # In single_teacher mode, explicitly use only the first available
        # teacher even if configs/teachers.yaml contains multiple enabled entries.
        # Otherwise augment_dataset_sprd() would see len(teachers) > 1 and
        # silently switch into the multi-teacher branch.
        if args.mode == "single_teacher":
            teachers = teachers[:1]

        if args.mode in ("multi_teacher", "multi_sample") and len(teachers) < 2:
            raise ValueError(
                f"{args.mode} mode requires at least 2 available teachers/samples, got {len(teachers)}"
            )

        client = teachers[0]
        logger.info(f"Loaded {len(teachers)} teacher client(s) from {args.teachers_config}")
    else:
        # Backward-compatible CLI fallback. Prefer --teachers_config because it
        # keeps base_url/api_key/model together in configs/teachers.yaml.
        if args.mode in ("multi_teacher", "multi_sample"):
            raise ValueError(f"{args.mode} mode requires --teachers_config")

        api_key = (
            args.api_key
            or os.environ.get("TEACHER_API_KEY")
            or os.environ.get("API_KEY")
        )
        if not api_key:
            raise ValueError(
                "No API key provided. Use --teachers_config configs/teachers.yaml, "
                "or pass --api_key, or set TEACHER_API_KEY/API_KEY."
            )

        if not args.model:
            raise ValueError(
                "Single-teacher CLI fallback requires --model. "
                "Recommended: use --teachers_config configs/teachers.yaml instead."
            )

        cfg = TeacherConfig(
            name="single_teacher",
            model=args.model,
            api_key=api_key,
            base_url=args.base_url,
            temperature=args.temperature,
        )
        client = TeacherClient(cfg)
        teachers = [client]
        logger.info(f"Single-teacher mode through teacher_clients.py: {args.model}")

    augment_dataset_sprd(
        dataset_path=args.dataset_path,
        output_path=args.output_path,
        teachers=teachers,
        client=client,
        resume=args.resume,
        batch_size=args.batch_size,
        schema=schema,
        num_workers=args.num_workers,
        clean_output=args.clean_output,
        output_style=args.output_style,
        keep_debug_fields=args.keep_debug_fields,
    )


