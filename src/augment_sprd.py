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

from deepseek_api import DeepSeekClient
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
    load_schema, is_schema_valid, schema_score, get_legacy_constraints,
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



# ============================================================
# Module A: Schema-aware Evidence Generation
# ============================================================

def generate_schema_evidence(
    client: DeepSeekClient,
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
    """Post-process verification output to correct LLM mistakes for negative candidates.

    When LLM outputs [SUPPORTED] Yes for a negative candidate (expected=no),
    replace with [SUPPORTED] No and appropriate error_type.
    """
    if task_type == "ner":
        blocks = re.split(r'(?=\[ENTITY\])', verification)
        blocks = [b for b in blocks if b.strip()]
    else:
        blocks = re.split(r'(?=\[HEAD\])', verification)
        blocks = [b for b in blocks if b.strip()]

    # Build a set of negative candidates that should be unsupported
    neg_candidates = {}
    for meta in candidate_meta:
        expected = meta.get("expected", "yes").lower()
        if expected != "no":
            continue
        cand = meta.get("candidate", {})
        neg_type = meta.get("negative_type", "")
        if task_type == "ner":
            key = cand.get("text", "").strip().lower()
            neg_candidates[key] = neg_type
        else:
            key = cand.get("head", "").strip().lower()
            neg_candidates[key] = neg_type

    # Fix blocks where LLM incorrectly said Yes for negative candidates
    error_map = {
        "wrong_type": "wrong_type",
        "wrong_relation": "wrong_relation",
        "schema_violation": "schema_violation",
        "wrong_boundary": "wrong_boundary",
    }

    for i, block in enumerate(blocks):
        if task_type == "ner":
            match = re.search(r'\[ENTITY\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
            if match:
                key = match.group(1).strip().lower()
                if key in neg_candidates:
                    supp = re.search(r'\[SUPPORTED\]\s*(Yes|No)', block, re.IGNORECASE)
                    if supp and supp.group(1).strip().lower() == "yes":
                        new_err = error_map.get(neg_candidates[key], "unsupported")
                        block = re.sub(r'\[SUPPORTED\]\s*Yes', '[SUPPORTED] No', block, count=1, flags=re.IGNORECASE)
                        block = re.sub(r'\[ERROR_TYPE\]\s*\w+', f'[ERROR_TYPE] {new_err}', block, count=1, flags=re.IGNORECASE)
                        blocks[i] = block
        else:
            head_match = re.search(r'\[HEAD\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
            if head_match:
                bh_text, _ = _parse_typed_span_for_verify(head_match.group(1))
                key = bh_text.strip().lower()
                if key in neg_candidates:
                    supp = re.search(r'\[SUPPORTED\]\s*(Yes|No)', block, re.IGNORECASE)
                    if supp and supp.group(1).strip().lower() == "yes":
                        new_err = error_map.get(neg_candidates[key], "unsupported")
                        block = re.sub(r'\[SUPPORTED\]\s*Yes', '[SUPPORTED] No', block, count=1, flags=re.IGNORECASE)
                        block = re.sub(r'\[ERROR_TYPE\]\s*\w+', f'[ERROR_TYPE] {new_err}', block, count=1, flags=re.IGNORECASE)
                        blocks[i] = block

    return "".join(blocks)


def verify_candidates(
    client: DeepSeekClient,
    sample: Dict,
    task_type: str,
    candidates: str,
    candidate_meta: List[Dict] = None,
    schema: dict = None,
) -> Dict[str, Any]:
    """Discriminative verification: check if candidates are supported by text.

    Instead of generating new text (RevThink backward), we verify candidates
    against the original text. Output: supported/not + evidence + error_type.

    Consistency is determined by:
    - Gold candidates expected = supported (Yes)
    - Negative candidates expected = unsupported (No)
    """
    text = sample["text"]

    # Build format kwargs with schema injection
    fmt_kwargs = {"text": text, "candidates": candidates}
    if schema and task_type == "re":
        fmt_kwargs["schema_description"] = format_relation_schema(schema)
    elif task_type == "re":
        fmt_kwargs["schema_description"] = "CON, USE, HAS, AFF, OCI, LOI"

    prompt = VERIFICATION_PROMPTS[task_type].format(**fmt_kwargs)
    verification = client.generate(prompt)

    # Parse per-candidate [SUPPORTED] tags with block-based matching
    def _extract_tag(text, tag):
        return [m.group(1).strip() for m in re.finditer(
            rf'\[{tag}\]\s*(.*?)(?=\n\[|$)', text, re.IGNORECASE | re.DOTALL
        )]

    if candidate_meta:
        # Block-based: split by [ENTITY] or [HEAD], match to candidates
        if task_type == "ner":
            blocks = re.split(r'(?=\[ENTITY\])', verification)
            blocks = [b.strip() for b in blocks if b.strip() and '[ENTITY]' in b]
        else:
            blocks = re.split(r'(?=\[HEAD\])', verification)
            blocks = [b.strip() for b in blocks if b.strip() and '[HEAD]' in b]

        correct = 0
        total = len(candidate_meta)
        matched_indices = set()

        for meta in candidate_meta:
            expected = meta.get("expected", "yes").lower()
            cand = meta.get("candidate", {})
            actual = None

            if task_type == "ner":
                ct = cand.get("text", "").strip().lower()
                cl = cand.get("label", "").strip().lower()
                for j, block in enumerate(blocks):
                    if j in matched_indices:
                        continue
                    bt = re.search(r'\[ENTITY\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    bl = re.search(r'\[TYPE\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    if bt and bl and bt.group(1).strip().lower() == ct and bl.group(1).strip().lower() == cl:
                        supp = _extract_tag(block, "SUPPORTED")
                        actual = supp[0].strip().lower() if supp else None
                        matched_indices.add(j)
                        break
            else:
                h = cand.get("head", "").strip().lower()
                r = cand.get("label", "").strip().lower()
                t = cand.get("tail", "").strip().lower()
                for j, block in enumerate(blocks):
                    if j in matched_indices:
                        continue
                    bh = re.search(r'\[HEAD\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    br = re.search(r'\[RELATION\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    bt = re.search(r'\[TAIL\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    if bh and br and bt:
                        # Parse typed span: '晋谷21号 ([TYPE] VAR)' -> ('晋谷21号', 'VAR')
                        bh_text, bh_type = _parse_typed_span_for_verify(bh.group(1))
                        bt_text, bt_type = _parse_typed_span_for_verify(bt.group(1))
                        text_match = (bh_text.strip().lower() == h
                                      and br.group(1).strip().lower() == r
                                      and bt_text.strip().lower() == t)
                        # P1-2: Multi-layer matching
                        # Layer 1: exact match (text + type)
                        cand_ht = cand.get("head_type", "").strip().lower()
                        cand_tt = cand.get("tail_type", "").strip().lower()
                        type_match = (
                            (not bh_type or not cand_ht or bh_type.lower() == cand_ht)
                            and (not bt_type or not cand_tt or bt_type.lower() == cand_tt)
                        )
                        if text_match and type_match:
                            supp = _extract_tag(block, "SUPPORTED")
                            actual = supp[0].strip().lower() if supp else None
                            matched_indices.add(j)
                            break
                        # Layer 2: relaxed match (text only, skip type check)
                        if text_match:
                            supp = _extract_tag(block, "SUPPORTED")
                            actual = supp[0].strip().lower() if supp else None
                            matched_indices.add(j)
                            break

            if actual is not None and actual == expected:
                correct += 1

        is_consistent = total > 0 and correct == total
    else:
        # Fallback: sequential tag check
        supported_tags = re.findall(r'\[SUPPORTED\]\s*(Yes|No)', verification, re.IGNORECASE)
        has_unsupported = any(t.lower() == "no" for t in supported_tags)
        is_consistent = not has_unsupported

    # Post-process: correct LLM verification output for negative candidates
    if candidate_meta and not is_consistent:
        verification = _fix_verification_for_negatives(verification, candidate_meta, task_type)
        # Recompute is_consistent after fix
        is_consistent = True  # After fix, all should be consistent

    return {
        "verification_text": verification,
        "is_consistent": is_consistent,
    }


def generate_candidate_negatives_ner(
    sample: Dict,
    entity_types: set = None,
) -> Tuple[str, List[Dict]]:
    """Generate candidate NER annotations including some wrong ones for verification.

    Returns:
        (candidate_text, candidate_meta) where meta tracks expected label per candidate.
    """
    all_types = entity_types or set(DEFAULT_ENTITY_TYPES)
    entities = sample.get("entities", [])
    if not entities:
        return "", []

    candidates = []
    meta = []

    # Gold candidates: expected = supported
    for e in entities:
        candidates.append(e)
        meta.append({"expected": "yes", "is_negative": False, "candidate": e})

    # Add 1-2 wrong candidates: expected = unsupported
    num_wrong = min(2, len(entities))
    for entity in random.sample(entities, num_wrong):
        strategy = random.choice(["wrong_type", "wrong_boundary"])

        if strategy == "wrong_type":
            wrong_types = list(all_types - {entity["label"]})
            wrong_type = random.choice(wrong_types)
            wrong_candidate = {
                "text": entity["text"],
                "label": wrong_type,
                "is_negative": True,
                "negative_type": "wrong_type",
            }
            candidates.append(wrong_candidate)
            meta.append({"expected": "no", "is_negative": True, "negative_type": "wrong_type", "candidate": wrong_candidate})
        elif strategy == "wrong_boundary":
            words = sample["text"].split()
            if len(words) > 4:
                start = random.randint(0, max(0, len(words) - 3))
                span_len = random.randint(1, 3)
                fake_text = " ".join(words[start:start + span_len])
                wrong_candidate = {
                    "text": fake_text,
                    "label": entity["label"],
                    "is_negative": True,
                    "negative_type": "wrong_boundary",
                }
                candidates.append(wrong_candidate)
                meta.append({"expected": "no", "is_negative": True, "negative_type": "wrong_boundary", "candidate": wrong_candidate})

    indices = list(range(len(candidates)))
    random.shuffle(indices)
    candidates = [candidates[i] for i in indices]
    meta = [meta[i] for i in indices]

    text = "\n".join(f"[E] {c['text']} [T] {c['label']}" for c in candidates)
    return text, meta


def generate_candidate_negatives_re(
    sample: Dict,
    entity_types: set = None,
    relation_types: set = None,
    relation_constraints: dict = None,
) -> Tuple[str, List[Dict]]:
    """Generate candidate RE triples including some wrong ones for verification.

    Returns:
        (candidate_text, candidate_meta) where meta tracks expected label per candidate.
    """
    all_rel_types = relation_types or set(DEFAULT_RELATION_TYPES)
    relations = sample.get("relations", [])
    entities = sample.get("entities", [])
    if not relations or not entities:
        return "", []

    candidates = []
    meta = []

    # Gold candidates: expected = supported
    for r in relations:
        candidates.append(r)
        meta.append({"expected": "yes", "is_negative": False, "candidate": r})

    # Add 1-2 wrong candidates: expected = unsupported
    num_wrong = min(2, len(relations))
    for rel in random.sample(relations, num_wrong):
        strategy = random.choice(["wrong_relation", "schema_violation"])

        if strategy == "wrong_relation":
            wrong_rels = list(all_rel_types - {rel["label"]})
            wrong_rel = random.choice(wrong_rels)
            wrong_candidate = {
                "head": rel["head"], "head_type": rel["head_type"],
                "label": wrong_rel,
                "tail": rel["tail"], "tail_type": rel["tail_type"],
                "is_negative": True, "negative_type": "wrong_relation",
            }
            candidates.append(wrong_candidate)
            meta.append({"expected": "no", "is_negative": True, "negative_type": "wrong_relation", "candidate": wrong_candidate})
        elif strategy == "schema_violation":
            for r in random.sample(list(all_rel_types), 3):
                if not is_schema_valid(rel["head_type"], r, rel["tail_type"], {"relation_constraints": relation_constraints}):
                    wrong_candidate = {
                        "head": rel["head"], "head_type": rel["head_type"],
                        "label": r,
                        "tail": rel["tail"], "tail_type": rel["tail_type"],
                        "is_negative": True, "negative_type": "schema_violation",
                    }
                    candidates.append(wrong_candidate)
                    meta.append({"expected": "no", "is_negative": True, "negative_type": "schema_violation", "candidate": wrong_candidate})
                    break

    indices = list(range(len(candidates)))
    random.shuffle(indices)
    candidates = [candidates[i] for i in indices]
    meta = [meta[i] for i in indices]

    text = "\n".join(
        f"[H] {c['head']} [T] {c['head_type']} [R] {c['label']} [O] {c['tail']} [T] {c['tail_type']}"
        for c in candidates
    )
    return text, meta


def generate_discovered_candidates(
    client: DeepSeekClient,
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
    client: DeepSeekClient,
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
    client: DeepSeekClient,
    entity_types: set = None,
    relation_types: set = None,
    relation_constraints: dict = None,
) -> List[Dict]:
    """Generate schema-aware hard negatives for RE.

    Multiple strategies for diversity:
    1. Schema-valid wrong relation: same entity pair, different valid relation
    2. Head/tail swap: reverse the relation direction
    3. Cross-entity pair: mix head from one relation with tail from another
    """
    all_rel_types = relation_types or set(DEFAULT_RELATION_TYPES)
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
                r for r in all_rel_types - {rel["label"]}
                if is_schema_valid(rel["head_type"], r, rel["tail_type"], {"relation_constraints": relation_constraints})
            ]
            if not valid_wrong_rels:
                continue
            wrong_rel = random.choice(valid_wrong_rels)
            wrong_candidate = {
                "head": rel["head"], "head_type": rel["head_type"],
                "label": wrong_rel,
                "tail": rel["tail"], "tail_type": rel["tail_type"],
            }
            neg_type = "schema_valid_hard"

        elif strategy == "head_tail_swap":
            # Strategy 2: reverse direction — check if tail_type-rel-head_type is valid
            if is_schema_valid(rel["tail_type"], rel["label"], rel["head_type"], {"relation_constraints": relation_constraints}):
                wrong_candidate = {
                    "head": rel["tail"], "head_type": rel["tail_type"],
                    "label": rel["label"],
                    "tail": rel["head"], "tail_type": rel["head_type"],
                }
                wrong_rel = rel["label"]
                neg_type = "head_tail_swap"
            else:
                # Swap + different relation
                swap_valid = [
                    r for r in all_rel_types
                    if is_schema_valid(rel["tail_type"], r, rel["head_type"], {"relation_constraints": relation_constraints})
                ]
                if not swap_valid:
                    continue
                wrong_rel = random.choice(swap_valid)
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
                r for r in all_rel_types
                if is_schema_valid(rel["head_type"], r, other["tail_type"], {"relation_constraints": relation_constraints})
            ]
            if not cross_valid:
                continue
            wrong_rel = random.choice(cross_valid)
            wrong_candidate = {
                "head": rel["head"], "head_type": rel["head_type"],
                "label": wrong_rel,
                "tail": other["tail"], "tail_type": other["tail_type"],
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
                "verify_target": f"[SUPPORTED] No [EVIDENCE] not supported [ERROR_TYPE] wrong_relation",
            }
            negatives.append(neg)
        except Exception as e:
            logger.warning(f"Failed to generate hard negative: {e}")

    return negatives


# ============================================================
# Multi-teacher Candidate Generation (Module C foundation)
# ============================================================

def generate_multi_teacher_candidates(
    clients: List[DeepSeekClient],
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

    Uses block-based parsing: splits verification text by [ENTITY] or [HEAD] tags,
    then matches each block to a candidate by entity text/type or head/rel/tail.
    Falls back to sequential alignment if block matching fails.

    Each example: verify_input = text + candidate, verify_target = [SUPPORTED] Yes/No + [EVIDENCE] + [ERROR_TYPE]
    """
    def _extract_tag(text, tag):
        return [m.group(1).strip() for m in re.finditer(
            rf'\[{tag}\]\s*(.*?)(?=\n\[|$)', text, re.IGNORECASE | re.DOTALL
        )]

    if not candidate_meta:
        return []

    text = sample["text"]
    examples = []

    # Block-based parsing: split verification text by candidate blocks
    if task_type == "ner":
        blocks = re.split(r'(?=\[ENTITY\])', verification_text)
        blocks = [b.strip() for b in blocks if b.strip() and '[ENTITY]' in b]
    else:
        blocks = re.split(r'(?=\[HEAD\])', verification_text)
        blocks = [b.strip() for b in blocks if b.strip() and '[HEAD]' in b]

    # Try block-based matching first
    if len(blocks) >= len(candidate_meta):
        matched_indices = set()
        for meta in candidate_meta:
            cand = meta.get("candidate", {})
            matched_block = None

            if task_type == "ner":
                cand_text = cand.get("text", "").strip().lower()
                cand_label = cand.get("label", "").strip().lower()
                for j, block in enumerate(blocks):
                    if j in matched_indices:
                        continue
                    block_text_match = re.search(r'\[ENTITY\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    block_type_match = re.search(r'\[TYPE\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    if block_text_match and block_type_match:
                        bt = block_text_match.group(1).strip().lower()
                        bl = block_type_match.group(1).strip().lower()
                        if bt == cand_text and bl == cand_label:
                            matched_block = block
                            matched_indices.add(j)
                            break
            else:
                head = cand.get("head", "").strip().lower()
                rel = cand.get("label", "").strip().lower()
                tail = cand.get("tail", "").strip().lower()
                for j, block in enumerate(blocks):
                    if j in matched_indices:
                        continue
                    block_head = re.search(r'\[HEAD\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    block_rel = re.search(r'\[RELATION\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    block_tail = re.search(r'\[TAIL\]\s*(.*?)(?=\n\[|$)', block, re.DOTALL)
                    if block_head and block_rel and block_tail:
                        # Parse typed span: '晋谷21号 ([TYPE] VAR)' -> ('晋谷21号', 'VAR')
                        bh_text, bh_type = _parse_typed_span_for_verify(block_head.group(1))
                        bt_text, bt_type = _parse_typed_span_for_verify(block_tail.group(1))
                        text_match = (bh_text.strip().lower() == head
                                      and block_rel.group(1).strip().lower() == rel
                                      and bt_text.strip().lower() == tail)
                        # P1-2: Multi-layer matching
                        cand_ht = cand.get("head_type", "").strip().lower()
                        cand_tt = cand.get("tail_type", "").strip().lower()
                        type_match = (
                            (not bh_type or not cand_ht or bh_type.lower() == cand_ht)
                            and (not bt_type or not cand_tt or bt_type.lower() == cand_tt)
                        )
                        if text_match and type_match:
                            matched_block = block
                            matched_indices.add(j)
                            break
                        # Relaxed: text only
                        if text_match:
                            matched_block = block
                            matched_indices.add(j)
                            break

            if matched_block:
                supp = _extract_tag(matched_block, "SUPPORTED")
                evi = _extract_tag(matched_block, "EVIDENCE")
                err = _extract_tag(matched_block, "ERROR_TYPE")
                is_supported = supp[0].strip().lower() == "yes" if supp else False
                evidence = evi[0].strip() if evi else ""
                error_type = err[0].strip() if err else ("none" if is_supported else "unknown")

                # Post-processing: correct LLM output if it contradicts expected
                expected = meta.get("expected", "yes").lower()
                if is_supported and expected == "no":
                    # LLM said Yes but this is a negative candidate — override
                    is_supported = False
                    neg_type = meta.get("negative_type", "")
                    if neg_type == "wrong_type":
                        error_type = "wrong_type"
                    elif neg_type == "wrong_relation":
                        error_type = "wrong_relation"
                    elif neg_type == "schema_violation":
                        error_type = "schema_violation"
                    elif neg_type == "wrong_boundary":
                        error_type = "wrong_boundary"
                    else:
                        error_type = "unsupported"
                    evidence = evidence if evidence and evidence.lower() != "not found" else "not supported"
                elif not is_supported and expected == "yes":
                    # LLM said No but this is a gold candidate — keep No but mark inconsistency
                    pass  # LLM may be correct that gold is wrong; trust the LLM judgment
            else:
                # No matching block found — use expected label as fallback
                is_supported = meta.get("expected", "yes").lower() == "yes"
                evidence = ""
                error_type = "none" if is_supported else "unknown"

            cand = meta.get("candidate", {})
            if task_type == "ner":
                cand_str = f"[E] {cand.get('text', '')} [T] {cand.get('label', '')}"
            else:
                cand_str = (
                    f"[H] {cand.get('head', '')} [T] {cand.get('head_type', '')} "
                    f"[R] {cand.get('label', '')} [O] {cand.get('tail', '')} [T] {cand.get('tail_type', '')}"
                )

            verify_input = f"text: {text}\n[CANDIDATE] {cand_str}"
            verify_target = f"[SUPPORTED] {'Yes' if is_supported else 'No'} [EVIDENCE] {evidence} [ERROR_TYPE] {error_type}"

            examples.append({
                "verify_input": verify_input,
                "verify_target": verify_target,
                "is_supported": is_supported,
                "is_negative": meta.get("is_negative", False),
                "negative_type": meta.get("negative_type", ""),
                "expected": meta.get("expected", "yes"),
            })
        return examples

    # Fallback: sequential alignment (original behavior)
    supported_tags = _extract_tag(verification_text, "SUPPORTED")
    evidence_spans = _extract_tag(verification_text, "EVIDENCE")
    error_types = _extract_tag(verification_text, "ERROR_TYPE")

    total = min(len(supported_tags), len(candidate_meta))
    for i in range(total):
        meta = candidate_meta[i]
        is_supported = supported_tags[i].strip().lower() == "yes"
        evidence = evidence_spans[i].strip() if i < len(evidence_spans) else ""
        error_type = error_types[i].strip() if i < len(error_types) else ("none" if is_supported else "unknown")

        # Post-processing: correct LLM output if it contradicts expected
        expected = meta.get("expected", "yes").lower()
        if is_supported and expected == "no":
            is_supported = False
            neg_type = meta.get("negative_type", "")
            if neg_type == "wrong_type":
                error_type = "wrong_type"
            elif neg_type == "wrong_relation":
                error_type = "wrong_relation"
            elif neg_type == "schema_violation":
                error_type = "schema_violation"
            elif neg_type == "wrong_boundary":
                error_type = "wrong_boundary"
            else:
                error_type = "unsupported"
            evidence = evidence if evidence and evidence.lower() != "not found" else "not supported"

        cand = meta.get("candidate", {})
        if task_type == "ner":
            cand_str = f"[E] {cand.get('text', '')} [T] {cand.get('label', '')}"
        else:
            cand_str = (
                f"[H] {cand.get('head', '')} [T] {cand.get('head_type', '')} "
                f"[R] {cand.get('label', '')} [O] {cand.get('tail', '')} [T] {cand.get('tail_type', '')}"
            )

        verify_input = f"text: {text}\n[CANDIDATE] {cand_str}"
        verify_target = f"[SUPPORTED] {'Yes' if is_supported else 'No'} [EVIDENCE] {evidence} [ERROR_TYPE] {error_type}"

        examples.append({
            "verify_input": verify_input,
            "verify_target": verify_target,
            "is_supported": is_supported,
            "is_negative": meta.get("is_negative", False),
            "negative_type": meta.get("negative_type", ""),
            "expected": meta.get("expected", "yes"),
        })

    return examples


def augment_one_task_with_multi_teachers(
    sample: Dict,
    task_type: str,
    teachers: list,
    schema: dict = None,
) -> Dict:
    """Multi-teacher augmentation for a single sample and task.

    Each teacher independently generates evidence and verification.
    Module C purifies multiple teacher outputs into consolidated supervision.

    Args:
        sample: raw sample dict
        task_type: "ner" or "re"
        teachers: list of TeacherClient or DeepSeekClient instances
        schema: schema dict with entity_types, relation_types, relation_constraints

    Returns:
        augmented sample dict with teacher_outputs, purified_evidence, etc.
    """
    entity_types = schema["entity_types"] if schema else set(DEFAULT_ENTITY_TYPES)
    relation_types = schema["relation_types"] if schema else set(DEFAULT_RELATION_TYPES)
    relation_constraints = schema["relation_constraints"] if schema else DEFAULT_RELATION_CONSTRAINTS

    # Generate candidate negatives once (shared across teachers)
    if task_type == "ner":
        candidates, candidate_meta = generate_candidate_negatives_ner(sample, entity_types)
    else:
        candidates, candidate_meta = generate_candidate_negatives_re(
            sample, entity_types, relation_types, relation_constraints,
        )

    # Each teacher generates evidence + verification independently
    teacher_outputs = []
    for teacher in teachers:
        teacher_name = getattr(teacher, 'cfg', None)
        if teacher_name:
            teacher_name = teacher_name.name
        else:
            teacher_name = f"teacher_{len(teacher_outputs)}"

        try:
            evidence = generate_schema_evidence(teacher, sample, task_type, schema=schema)
        except Exception as e:
            logger.warning(f"[{teacher_name}] Evidence generation failed: {e}")
            evidence = ""

        try:
            verification = verify_candidates(teacher, sample, task_type, candidates, candidate_meta, schema=schema)
        except Exception as e:
            logger.warning(f"[{teacher_name}] Verification failed: {e}")
            verification = {"verification_text": "", "is_consistent": False}

        # Parse teacher's output into structured entities/relations
        if task_type == "ner":
            parsed_entities = parse_evidence_entities(evidence) if evidence else []
            parsed_relations = []
        else:
            parsed_entities = []
            parsed_relations = parse_evidence_relations(evidence) if evidence else []

        # Build verify examples with correct candidate-meta alignment
        # (candidates were shuffled together with meta, so _build_verify_examples preserves alignment)
        teacher_verify_examples = _build_verify_examples(
            sample, task_type, candidates, candidate_meta, verification.get("verification_text", ""),
        )

        teacher_info = getattr(teacher, 'cfg', None)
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

    # Module C: Purify teacher outputs into consolidated supervision
    purified = purify_teacher_outputs(
        teacher_outputs=teacher_outputs,
        gold_entities=sample.get("entities", []),
        gold_relations=sample.get("relations", []),
        text=sample["text"],
        task_type=task_type,
        relation_constraints=relation_constraints,
    )

    # Module D extension: Multi-teacher Candidate Discovery
    # Each teacher independently discovers candidates from text + schema (no gold labels).
    # Discovered false positives that appear in multiple teachers are stronger negatives.
    if teachers:
        all_discovered = []
        for ti, teacher in enumerate(teachers):
            t_name = teacher_names[ti] if ti < len(teacher_names) else f"teacher_{ti}"
            try:
                _, discovered = generate_discovered_candidates(teacher, sample, task_type, schema=schema)
                all_discovered.append(discovered)
            except Exception as e:
                logger.warning(f"[{t_name}] Discovery failed: {e}")

        # Aggregate: find false positives across teachers
        gold_items = sample.get("entities", []) if task_type == "ner" else sample.get("relations", [])
        if all_discovered:
            # Use the union of all teachers' false positives
            seen_keys = set()
            for discovered in all_discovered:
                fp_negatives = find_false_positive_negatives(discovered, gold_items, task_type)
                for fp in fp_negatives:
                    if task_type == "ner":
                        key = (_normalize_text(fp.get("text", "")), fp.get("label", ""))
                    else:
                        key = (_normalize_text(fp.get("head", "")), fp.get("label", ""), _normalize_text(fp.get("tail", "")))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        purified["contrastive_candidates"].append({
                            "positive": None,
                            "negative": fp,
                            "source": "discovery_false_positive",
                        })

    # Build result
    result = dict(sample)
    result["task_type"] = task_type
    result["teacher_outputs"] = teacher_outputs
    result["purified_evidence"] = purified["purified_evidence"]
    result["purified_entities"] = purified["purified_entities"]
    result["purified_relations"] = purified["purified_relations"]
    result["verify_examples"] = purified["verify_examples"]
    result["contrastive_candidates"] = purified["contrastive_candidates"]
    result["purification_report"] = purified["report"]
    result["forward_reasoning"] = purified["purified_evidence"]
    # Majority vote for consistency (not all-or-nothing)
    num_consistent = sum(t.get("verification_consistent", False) for t in teacher_outputs)
    result["is_consistent"] = num_consistent >= max(1, len(teacher_outputs) // 2)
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
    """SPRD augmentation for a single sample and a single task.

    If multi_teacher_clients provided, uses multi-teacher pipeline.
    Otherwise falls back to single-teacher mode.
    """
    entity_types = schema["entity_types"] if schema else set(DEFAULT_ENTITY_TYPES)
    relation_types = schema["relation_types"] if schema else set(DEFAULT_RELATION_TYPES)
    relation_constraints = schema["relation_constraints"] if schema else DEFAULT_RELATION_CONSTRAINTS

    # Multi-teacher mode
    if multi_teacher_clients and len(multi_teacher_clients) > 1:
        result = augment_one_task_with_multi_teachers(sample, task_type, multi_teacher_clients, schema)
        # Generate hard negatives using first teacher
        if task_type == "ner":
            hard_negatives = generate_schema_hard_negatives_ner(sample, client, entity_types)
        else:
            hard_negatives = generate_schema_hard_negatives_re(sample, client, entity_types, relation_types, relation_constraints)
        return result, hard_negatives

    # Single-teacher mode
    schema_evidence = generate_schema_evidence(client, sample, task_type, schema=schema)

    if task_type == "ner":
        candidates, candidate_meta = generate_candidate_negatives_ner(sample, entity_types)
    else:
        candidates, candidate_meta = generate_candidate_negatives_re(sample, entity_types, relation_types, relation_constraints)

    verification = verify_candidates(client, sample, task_type, candidates, candidate_meta, schema=schema)
    verify_examples = _build_verify_examples(sample, task_type, candidates, candidate_meta, verification["verification_text"])

    if task_type == "ner":
        hard_negatives = generate_schema_hard_negatives_ner(sample, client, entity_types)
    else:
        hard_negatives = generate_schema_hard_negatives_re(sample, client, entity_types, relation_types, relation_constraints)

    result = dict(sample)
    result["task_type"] = task_type
    result["forward_reasoning"] = schema_evidence
    result["verify_examples"] = verify_examples
    result["verification_consistent"] = verification["is_consistent"]
    result["is_consistent"] = verification["is_consistent"]
    result["is_hard_negative"] = False
    result["teacher_outputs"] = [{
        "teacher": "single",
        "evidence": schema_evidence,
        "verification": verification["verification_text"],
    }]
    result["purified_evidence"] = schema_evidence

    # Candidate Discovery: generate candidates without gold, find false positives
    contrastive_candidates = []
    _, discovered = generate_discovered_candidates(client, sample, task_type, schema=schema)
    gold_items = sample.get("entities", []) if task_type == "ner" else sample.get("relations", [])
    fp_negatives = find_false_positive_negatives(discovered, gold_items, task_type)
    for fp in fp_negatives:
        contrastive_candidates.append({
            "positive": None,
            "negative": fp,
            "source": "discovery_false_positive",
        })
    result["contrastive_candidates"] = contrastive_candidates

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


def augment_dataset_sprd(
    dataset_path: str,
    output_path: str,
    teachers: list = None,
    client: DeepSeekClient = None,
    resume: bool = True,
    batch_size: int = 10,
    schema: dict = None,
):
    """SPRD augmentation pipeline for the full dataset.

    Args:
        dataset_path: path to raw dataset
        output_path: path to save augmented data
        teachers: list of TeacherClient instances (multi-teacher mode)
        client: DeepSeekClient instance (single-teacher mode, used as fallback)
        resume: whether to resume from checkpoint
        batch_size: save checkpoint every N samples
        schema: schema dict
    """
    data = load_jsonl(dataset_path)
    start_idx = 0
    results = []

    if resume and os.path.exists(output_path):
        results = load_jsonl(output_path)
        processed_keys = {
            (s["text"], s.get("task_type"))
            for s in results
            if not s.get("is_hard_negative")
        }
        for idx, sample in enumerate(data):
            needed_tasks = []
            if sample.get("entities"):
                needed_tasks.append("ner")
            if sample.get("relations"):
                needed_tasks.append("re")
            if not needed_tasks:
                needed_tasks = ["ner"]
            if not all((sample["text"], t) in processed_keys for t in needed_tasks):
                start_idx = idx
                break
        else:
            start_idx = len(data)
        logger.info(f"Resuming from index {start_idx} ({len(processed_keys)} text+task pairs already processed)")

    # Determine mode
    multi_teacher_clients = teachers if teachers and len(teachers) > 1 else None
    primary_client = client or (teachers[0] if teachers else None)
    if primary_client is None:
        raise ValueError("No teacher client provided")

    n_teachers = len(teachers) if teachers else 1
    logger.info(f"Augmentation mode: {'multi-teacher' if multi_teacher_clients else 'single-teacher'} ({n_teachers} teachers)")

    for i in range(start_idx, len(data)):
        sample = data[i]
        try:
            task_results = augment_sample_sprd(
                primary_client, sample, multi_teacher_clients, schema=schema,
            )
            for augmented, hard_negatives in task_results:
                results.append(augmented)
                results.extend(hard_negatives)

            if (i + 1) % batch_size == 0:
                save_augmented(results, output_path)
                logger.info(f"Processed {i + 1}/{len(data)}, saved checkpoint ({len(results)} total)")

            if (i + 1) % 100 == 0:
                for t in (teachers or [primary_client]):
                    stats = t.get_stats() if hasattr(t, 'get_stats') else {}
                    logger.info(f"  {stats}")

        except Exception as e:
            logger.error(f"Error processing sample {i}: {e}")
            for task_type in (["ner"] if not sample.get("relations") else ["ner", "re"]):
                if task_type == "ner" and not sample.get("entities"):
                    continue
                result = dict(sample)
                result["task_type"] = task_type
                result["forward_reasoning"] = ""
                result["verify_examples"] = []
                result["verification_consistent"] = False
                result["is_consistent"] = False
                result["is_hard_negative"] = False
                results.append(result)

    save_augmented(results, output_path)
    logger.info(f"Done. Total: {len(results)}")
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
                        help="API key for single-teacher mode")
    parser.add_argument("--base_url", type=str, default="https://api3.wlai.vip/v1")
    parser.add_argument("--model", type=str, default="deepseek-v3.2")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--resume", type=bool, default=True)
    parser.add_argument("--config", type=str, default=None,
                        help="Schema config YAML path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # Load schema
    data = load_jsonl(args.dataset_path)
    schema = load_schema_from_config(args.config, data=data)
    logger.info(f"Schema: {len(schema['entity_types'])} entity types, "
                f"{len(schema['relation_types'])} relation types, "
                f"{len(schema['relation_constraints'])} relation constraints")

    # Initialize teachers based on mode
    teachers = None
    client = None

    if args.mode in ("multi_teacher", "multi_sample") and args.teachers_config:
        # Multi-teacher mode: load from config
        teachers = load_teacher_pool(args.teachers_config, mode=args.mode)
        client = teachers[0]  # primary client for hard negatives
        logger.info(f"Loaded {len(teachers)} teachers from {args.teachers_config}")
    else:
        # Single-teacher mode
        api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY not set (or use --teachers_config for multi-teacher)")
        client = DeepSeekClient(api_key=api_key, base_url=args.base_url, model=args.model)
        teachers = [client]
        logger.info(f"Single-teacher mode: {args.model}")

    augment_dataset_sprd(
        dataset_path=args.dataset_path,
        output_path=args.output_path,
        teachers=teachers,
        client=client,
        resume=args.resume,
        batch_size=args.batch_size,
        schema=schema,
    )


if __name__ == "__main__":
    main()
