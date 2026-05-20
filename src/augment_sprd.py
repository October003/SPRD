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


def get_task_type(sample: Dict) -> str:
    return "re" if sample.get("relations") else "ner"


def _normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip().lower())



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

    # Parse per-candidate [SUPPORTED] tags
    supported_tags = re.findall(r'\[SUPPORTED\]\s*(Yes|No)', verification, re.IGNORECASE)

    if candidate_meta and supported_tags:
        # Check consistency: gold should be Yes, negative should be No
        correct = 0
        total = min(len(supported_tags), len(candidate_meta))
        for i in range(total):
            expected = candidate_meta[i].get("expected", "yes")
            actual = supported_tags[i].strip().lower()
            if expected.lower() == actual:
                correct += 1
        is_consistent = total > 0 and correct == total
    else:
        # Fallback: no metadata, check all supported
        has_unsupported = any(t.lower() == "no" for t in supported_tags)
        is_consistent = not has_unsupported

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

    Focus on schema-valid hard negatives: same entity pair, wrong relation
    that still satisfies type constraints (hardest negatives).
    """
    all_rel_types = relation_types or set(DEFAULT_RELATION_TYPES)
    relations = sample.get("relations", [])
    entities = sample.get("entities", [])
    if not relations or not entities:
        return []

    negatives = []
    rel = relations[0]

    # Strategy: schema-valid hard negative (same entity pair, different valid relation)
    valid_wrong_rels = []
    for r in all_rel_types - {rel["label"]}:
        if is_schema_valid(rel["head_type"], r, rel["tail_type"], {"relation_constraints": relation_constraints}):
            valid_wrong_rels.append(r)

    if valid_wrong_rels:
        wrong_rel = random.choice(valid_wrong_rels)
        correct_answer = linearize_relations(relations)
        prompt = HARD_NEGATIVE_SCHEMA_PROMPTS["re"].format(
            text=sample["text"],
            head=rel["head"], head_type=rel["head_type"],
            relation=wrong_rel,
            tail=rel["tail"], tail_type=rel["tail_type"],
            correct_answer=correct_answer,
        )

        try:
            explanation = client.generate(prompt)
            wrong_candidate = {
                "head": rel["head"], "head_type": rel["head_type"],
                "label": wrong_rel,
                "tail": rel["tail"], "tail_type": rel["tail_type"],
            }
            neg = {
                "text": sample["text"],
                "task_type": "re",
                "forward_reasoning": explanation,
                "negative_candidate": wrong_candidate,
                "negative_type": "schema_valid_hard",
                "is_hard_negative": True,
                "is_consistent": False,
                "verify_input": (
                    f"text: {sample['text']}\n[CANDIDATE] [H] {rel['head']} [T] {rel['head_type']} "
                    f"[R] {wrong_rel} [O] {rel['tail']} [T] {rel['tail_type']}"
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
    """Generate candidates from multiple teachers for later purification.

    Each teacher generates schema evidence independently with different temperatures.
    Returns list of evidence strings (one per teacher).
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

    Each example: verify_input = text + candidate, verify_target = [SUPPORTED] Yes/No + [EVIDENCE] + [ERROR_TYPE]
    """
    def _extract_tag(text, tag):
        return [m.group(1).strip() for m in re.finditer(
            rf'\[{tag}\]\s*(.*?)(?=\n\[|$)', text, re.IGNORECASE | re.DOTALL
        )]

    supported_tags = _extract_tag(verification_text, "SUPPORTED")
    evidence_spans = _extract_tag(verification_text, "EVIDENCE")
    error_types = _extract_tag(verification_text, "ERROR_TYPE")

    if not candidate_meta:
        return []

    examples = []
    text = sample["text"]
    total = min(len(supported_tags), len(candidate_meta))

    for i in range(total):
        meta = candidate_meta[i]
        is_supported = supported_tags[i].strip().lower() == "yes"
        evidence = evidence_spans[i].strip() if i < len(evidence_spans) else ""
        error_type = error_types[i].strip() if i < len(error_types) else ("none" if is_supported else "unknown")

        # Build candidate string from the actual candidate stored in meta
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
    result["contrastive_candidates"] = []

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
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com")
    parser.add_argument("--model", type=str, default="deepseek-chat")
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
