"""SPRD Augmentation Pipeline: Schema-aware Evidence + Bidirectional Verification.

Module A: Generate IE-specific structured evidence (span, trigger, schema, boundary)
Module B: Discriminative verification of candidates (supported/unsupported + error_type)
Module C: Foundation for multi-teacher purification (candidate generation)
"""

import json
import os
import re
import random
import logging
import argparse
from typing import List, Dict, Any, Set, Tuple, Optional

from deepseek_api import DeepSeekClient
from data_loader import (
    load_jsonl, linearize_sample, linearize_entities,
    linearize_relations, save_augmented, parse_entities, parse_relations,
)
from prompts import (
    SCHEMA_EVIDENCE_PROMPTS,
    VERIFICATION_PROMPTS,
    HARD_NEGATIVE_SCHEMA_PROMPTS,
)
from purification import DEFAULT_RELATION_CONSTRAINTS, purify_multi_teacher_output

logger = logging.getLogger(__name__)

DEFAULT_ENTITY_TYPES = {"CROP", "VAR", "TRT", "GST", "GENE", "QTL", "MRK", "CHR", "BM", "CROSS", "ABS", "BIS"}
DEFAULT_RELATION_TYPES = {"CON", "USE", "HAS", "AFF", "OCI", "LOI"}

def derive_schema_from_data(data: list) -> dict:
    """从训练数据自动推导 schema（实体类型、关系类型、类型约束）。

    扫描所有样本的 entities 和 relations 字段，提取:
    - 所有实体类型
    - 所有关系类型
    - 每种关系的 (head_type, tail_type) 组合
    """
    entity_types = set()
    relation_types = set()
    # relation -> set of (head_type, tail_type)
    relation_combos = {}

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

    # 转换为 constraints 格式: {rel: {head: [types], tail: [types]}}
    relation_constraints = {}
    for rel, combos in relation_combos.items():
        head_types = sorted(set(ht for ht, _ in combos))
        tail_types = sorted(set(tt for _, tt in combos))
        relation_constraints[rel] = {"head": head_types, "tail": tail_types}

    logger.info(
        f"Derived schema from data: {len(entity_types)} entity types, "
        f"{len(relation_types)} relation types, "
        f"{sum(len(v) for v in relation_combos.values())} relation type combinations"
    )

    return {
        "entity_types": entity_types,
        "relation_types": relation_types,
        "relation_constraints": relation_constraints,
    }


def load_schema_from_config(config_path: str = None, data: list = None) -> dict:
    """加载 schema 优先级: config 文件 > 数据推导 > 空。

    Args:
        config_path: 配置文件路径（可选）
        data: 训练数据（用于自动推导 schema）
    """
    # 从数据推导（默认）
    schema = derive_schema_from_data(data) if data else {
        "entity_types": set(),
        "relation_types": set(),
        "relation_constraints": {},
    }

    # config 覆盖（如果提供）
    if config_path and os.path.exists(config_path):
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        s = cfg.get("schema", {})
        if s.get("entity_types"):
            schema["entity_types"] = set(s["entity_types"])
            logger.info(f"Config override: {len(schema['entity_types'])} entity types")
        if s.get("relation_types"):
            schema["relation_types"] = set(s["relation_types"])
            logger.info(f"Config override: {len(schema['relation_types'])} relation types")
        if s.get("relation_constraints"):
            schema["relation_constraints"] = s["relation_constraints"]
            logger.info(f"Config override: {len(schema['relation_constraints'])} relation constraints")

    return schema


def get_task_type(sample: Dict) -> str:
    return "re" if sample.get("relations") else "ner"


def _normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip().lower())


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


# ============================================================
# Module A: Schema-aware Evidence Generation
# ============================================================

def generate_schema_evidence(
    client: DeepSeekClient,
    sample: Dict,
    task_type: str,
) -> str:
    """Generate IE-specific structured evidence for a sample.

    Uses SCHEMA_EVIDENCE_PROMPTS instead of generic CoT rationale.
    Evidence focuses on: span boundaries, triggers, schema validity.
    """
    text = sample["text"]
    # Use task-specific linearization to match prompt format
    if task_type == "ner":
        linearized = linearize_entities(sample.get("entities", []))
    else:
        linearized = linearize_relations(sample.get("relations", []))

    prompt = SCHEMA_EVIDENCE_PROMPTS[task_type].format(
        text=text, linearized=linearized,
    )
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
) -> Dict[str, Any]:
    """Discriminative verification: check if candidates are supported by text.

    Instead of generating new text (RevThink backward), we verify candidates
    against the original text. Output: supported/not + evidence + error_type.

    Consistency is determined by:
    - Gold candidates expected = supported (Yes)
    - Negative candidates expected = unsupported (No)
    """
    text = sample["text"]

    prompt = VERIFICATION_PROMPTS[task_type].format(
        text=text, candidates=candidates,
    )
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
        meta.append({"expected": "yes", "is_negative": False})

    # Add 1-2 wrong candidates: expected = unsupported
    num_wrong = min(2, len(entities))
    for entity in random.sample(entities, num_wrong):
        strategy = random.choice(["wrong_type", "wrong_boundary"])

        if strategy == "wrong_type":
            wrong_types = list(all_types - {entity["label"]})
            wrong_type = random.choice(wrong_types)
            candidates.append({
                "text": entity["text"],
                "label": wrong_type,
                "is_negative": True,
                "negative_type": "wrong_type",
            })
            meta.append({"expected": "no", "is_negative": True, "negative_type": "wrong_type"})
        elif strategy == "wrong_boundary":
            words = sample["text"].split()
            if len(words) > 4:
                start = random.randint(0, max(0, len(words) - 3))
                span_len = random.randint(1, 3)
                fake_text = " ".join(words[start:start + span_len])
                candidates.append({
                    "text": fake_text,
                    "label": entity["label"],
                    "is_negative": True,
                    "negative_type": "wrong_boundary",
                })
                meta.append({"expected": "no", "is_negative": True, "negative_type": "wrong_boundary"})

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
        meta.append({"expected": "yes", "is_negative": False})

    # Add 1-2 wrong candidates: expected = unsupported
    num_wrong = min(2, len(relations))
    for rel in random.sample(relations, num_wrong):
        strategy = random.choice(["wrong_relation", "schema_violation"])

        if strategy == "wrong_relation":
            wrong_rels = list(all_rel_types - {rel["label"]})
            wrong_rel = random.choice(wrong_rels)
            candidates.append({
                "head": rel["head"], "head_type": rel["head_type"],
                "label": wrong_rel,
                "tail": rel["tail"], "tail_type": rel["tail_type"],
                "is_negative": True, "negative_type": "wrong_relation",
            })
            meta.append({"expected": "no", "is_negative": True, "negative_type": "wrong_relation"})
        elif strategy == "schema_violation":
            for r in random.sample(list(all_rel_types), 3):
                if not check_schema_validity(rel["head_type"], r, rel["tail_type"], relation_constraints):
                    candidates.append({
                        "head": rel["head"], "head_type": rel["head_type"],
                        "label": r,
                        "tail": rel["tail"], "tail_type": rel["tail_type"],
                        "is_negative": True, "negative_type": "schema_violation",
                    })
                    meta.append({"expected": "no", "is_negative": True, "negative_type": "schema_violation"})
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
    """Generate schema-aware hard negatives for NER."""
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
            neg = dict(sample)
            neg["forward_reasoning"] = explanation
            neg["backward_text"] = ""
            neg["backward_pred"] = ""
            neg["is_hard_negative"] = True
            neg["negative_type"] = "wrong_type"
            neg["is_consistent"] = False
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
        if check_schema_validity(rel["head_type"], r, rel["tail_type"], relation_constraints):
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
            neg = dict(sample)
            neg["forward_reasoning"] = explanation
            neg["backward_text"] = ""
            neg["backward_pred"] = ""
            neg["is_hard_negative"] = True
            neg["negative_type"] = "schema_valid_hard"
            neg["is_consistent"] = False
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
            text = sample["text"]
            linearized = sample.get("linearized") or linearize_sample(sample)
            prompt = SCHEMA_EVIDENCE_PROMPTS[task_type].format(
                text=text, linearized=linearized,
            )
            evidence = client.generate(prompt, temperature=temp)
            candidates.append(evidence)
        except Exception as e:
            logger.warning(f"Teacher generation failed: {e}")
    return candidates


# ============================================================
# Main Augmentation Pipeline
# ============================================================

def augment_sample_sprd(
    client: DeepSeekClient,
    sample: Dict,
    multi_teacher_clients: Optional[List[DeepSeekClient]] = None,
    schema: dict = None,
) -> Tuple[Dict, List[Dict]]:
    """SPRD augmentation for a single sample.

    Module A: Generate schema-aware evidence
    Module B: Verify candidates discriminatively
    Module C: Multi-teacher candidates (optional)
    Module D: Generate schema-valid hard negatives
    """
    entity_types = schema["entity_types"] if schema else set(DEFAULT_ENTITY_TYPES)
    relation_types = schema["relation_types"] if schema else set(DEFAULT_RELATION_TYPES)
    relation_constraints = schema["relation_constraints"] if schema else DEFAULT_RELATION_CONSTRAINTS

    task_type = get_task_type(sample)

    # Module A: Schema-aware evidence generation
    schema_evidence = generate_schema_evidence(client, sample, task_type)

    # Module B: Bidirectional verification (discriminative)
    if task_type == "ner":
        candidates, candidate_meta = generate_candidate_negatives_ner(sample, entity_types)
    else:
        candidates, candidate_meta = generate_candidate_negatives_re(sample, entity_types, relation_types, relation_constraints)

    verification = verify_candidates(client, sample, task_type, candidates, candidate_meta)

    # Module C: Multi-teacher purification (if available)
    multi_teacher_evidence = []
    purified_entities, purified_relations = [], []
    if multi_teacher_clients:
        multi_teacher_evidence = generate_multi_teacher_candidates(
            multi_teacher_clients, sample, task_type,
        )
        if multi_teacher_evidence:
            purified_entities, purified_relations = purify_multi_teacher_output(
                multi_teacher_evidence=multi_teacher_evidence,
                original_text=sample["text"],
                task_type=task_type,
                gold_entities=sample.get("entities"),
                gold_relations=sample.get("relations"),
                relation_constraints=relation_constraints,
            )

    # Module D: Schema-valid hard negatives
    if task_type == "ner":
        hard_negatives = generate_schema_hard_negatives_ner(sample, client, entity_types)
    else:
        hard_negatives = generate_schema_hard_negatives_re(sample, client, entity_types, relation_types, relation_constraints)

    # Build result
    result = dict(sample)
    result["forward_reasoning"] = schema_evidence
    result["verification_reasoning"] = verification["verification_text"]
    result["verification_pred"] = linearize_sample(sample)
    result["verification_consistent"] = verification["is_consistent"]
    result["is_consistent"] = verification["is_consistent"]
    result["is_hard_negative"] = False

    # Multi-teacher data (for purification in training)
    if multi_teacher_evidence:
        result["multi_teacher_evidence"] = multi_teacher_evidence
    if purified_entities:
        result["purified_entities"] = purified_entities
    if purified_relations:
        result["purified_relations"] = purified_relations

    return result, hard_negatives


def augment_dataset_sprd(
    dataset_path: str,
    output_path: str,
    api_key: str,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-chat",
    temperature: float = 0.8,
    max_tokens: int = 1024,
    resume: bool = True,
    batch_size: int = 10,
    multi_teacher: bool = False,
    schema: dict = None,
):
    """SPRD augmentation pipeline for the full dataset."""
    data = load_jsonl(dataset_path)
    start_idx = 0
    results = []

    if resume and os.path.exists(output_path):
        results = load_jsonl(output_path)
        processed_texts = {s["text"] for s in results if not s.get("is_hard_negative")}
        for idx, sample in enumerate(data):
            if sample["text"] not in processed_texts:
                start_idx = idx
                break
        else:
            start_idx = len(data)
        logger.info(f"Resuming from index {start_idx} ({len(processed_texts)} texts already processed)")

    # Initialize clients
    client = DeepSeekClient(api_key=api_key, base_url=base_url, model=model)

    # Multi-teacher setup (Module C)
    multi_teacher_clients = None
    if multi_teacher:
        # Use different temperature for diversity (temperature passed to generate(), not constructor)
        multi_teacher_clients = [
            DeepSeekClient(api_key=api_key, base_url=base_url, model=model),
            DeepSeekClient(api_key=api_key, base_url=base_url, model=model),
        ]

    for i in range(start_idx, len(data)):
        sample = data[i]
        try:
            augmented, hard_negatives = augment_sample_sprd(
                client, sample, multi_teacher_clients, schema=schema,
            )
            results.append(augmented)
            results.extend(hard_negatives)

            if (i + 1) % batch_size == 0:
                save_augmented(results, output_path)
                logger.info(f"Processed {i + 1}/{len(data)}, saved checkpoint ({len(results)} total)")

            if (i + 1) % 100 == 0:
                stats = client.get_stats()
                logger.info(f"Stats: {stats}")

        except Exception as e:
            logger.error(f"Error processing sample {i}: {e}")
            result = dict(sample)
            result["forward_reasoning"] = ""
            result["verification_reasoning"] = ""
            result["verification_pred"] = ""
            result["verification_consistent"] = False
            result["is_consistent"] = False
            result["is_hard_negative"] = False
            results.append(result)

    save_augmented(results, output_path)
    stats = client.get_stats()
    logger.info(f"Done. Total: {len(results)}, Stats: {stats}")
    return results


def main():
    parser = argparse.ArgumentParser(description="SPRD Augmentation Pipeline")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com")
    parser.add_argument("--model", type=str, default="deepseek-chat")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--resume", type=bool, default=True)
    parser.add_argument("--multi_teacher", action="store_true",
                        help="Enable multi-teacher candidate generation")
    parser.add_argument("--config", type=str, default=None,
                        help="Config YAML path (for schema definition)")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY not set")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # 加载 schema 配置 (config > data auto-detect > defaults)
    data = load_jsonl(args.dataset_path)
    schema = load_schema_from_config(args.config, data=data)
    logger.info(f"Schema: {len(schema['entity_types'])} entity types, "
                f"{len(schema['relation_types'])} relation types, "
                f"{len(schema['relation_constraints'])} relation constraints")

    augment_dataset_sprd(
        dataset_path=args.dataset_path,
        output_path=args.output_path,
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        resume=args.resume,
        batch_size=args.batch_size,
        multi_teacher=args.multi_teacher,
        schema=schema,
    )


if __name__ == "__main__":
    main()
