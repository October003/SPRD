import json
import os
import re
import random
import logging
import argparse
from typing import List, Dict, Any, Set, Tuple

from deepseek_api import DeepSeekClient
from data_loader import load_jsonl, linearize_sample, linearize_entities, linearize_relations, save_augmented, parse_entities, parse_relations
from prompts import (
    FORWARD_REASONING_PROMPTS,
    BACKWARD_QUESTION_PROMPTS,
    BACKWARD_REASONING_PROMPTS,
    HARD_NEGATIVE_PROMPTS,
)

logger = logging.getLogger(__name__)

ALLOWED_ENTITY_LABELS = {"CROP", "VAR", "TRT", "GST", "GENE", "QTL", "MRK", "CHR", "BM", "CROSS", "ABS", "BIS"}
ALLOWED_REL_LABELS = {"CON", "USE", "HAS", "AFF", "OCI", "LOI"}


def get_task_type(sample: Dict) -> str:
    if sample.get("relations"):
        return "re"
    return "ner"


def _normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip().lower())


def validate_extraction(linearized: str, task_type: str) -> str:
    """Filter out invalid labels from model output."""
    if task_type == "ner":
        entities = parse_entities(linearized)
        valid = [e for e in entities if e['label'] in ALLOWED_ENTITY_LABELS]
        return " ".join(f"[E] {e['text']} [T] {e['label']}" for e in valid)
    else:
        relations = parse_relations(linearized)
        valid = [r for r in relations if r['label'] in ALLOWED_REL_LABELS
                 and r['head_type'] in ALLOWED_ENTITY_LABELS
                 and r['tail_type'] in ALLOWED_ENTITY_LABELS]
        return " ".join(
            f"[H] {r['head']} [T] {r['head_type']} [R] {r['label']} [O] {r['tail']} [T] {r['tail_type']}"
            for r in valid
        )


def _extract_entity_set(linearized: str) -> Set[Tuple[str, str]]:
    entities = parse_entities(linearized)
    return {(_normalize_text(e['text']), e['label']) for e in entities}


def _extract_relation_set(linearized: str) -> Set[Tuple[str, str, str, str, str]]:
    relations = parse_relations(linearized)
    return {
        (_normalize_text(r['head']), r['head_type'], r['label'],
         _normalize_text(r['tail']), r['tail_type'])
        for r in relations
    }


def check_verification_result(verification: str) -> bool:
    """Check if backward verification returned CORRECT verdict."""
    return "[VERDICT] CORRECT" in verification


def generate_hard_negatives_ner(sample: Dict, client: DeepSeekClient) -> List[Dict]:
    """Generate hard negative examples for NER by swapping entity types."""
    entities = sample.get("entities", [])
    if not entities:
        return []

    negatives = []
    # Generate 1 hard negative per sample
    selected = random.sample(entities, min(1, len(entities)))

    for entity in selected:
        # Strategy 1: Swap to a wrong type
        wrong_types = list(ALLOWED_ENTITY_LABELS - {entity['label']})
        wrong_type = random.choice(wrong_types)

        # Strategy 2: Use a non-entity span (pick a random word from text)
        text_words = sample["text"].split()
        if len(text_words) > 5:
            start = random.randint(0, max(0, len(text_words) - 3))
            span_len = random.randint(1, 3)
            fake_entity = " ".join(text_words[start:start + span_len])
        else:
            fake_entity = entity["text"]

        # Ask LLM to explain why the wrong annotation is wrong
        correct_answer = linearize_entities(entities)
        prompt = HARD_NEGATIVE_PROMPTS["ner"].format(
            text=sample["text"],
            entity_text=fake_entity,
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
            neg["is_consistent"] = False  # hard negatives are intentionally inconsistent
            negatives.append(neg)
        except Exception as e:
            logger.warning(f"Failed to generate hard negative: {e}")

    return negatives


def generate_hard_negatives_re(sample: Dict, client: DeepSeekClient) -> List[Dict]:
    """Generate 1 hard negative example for RE by randomly picking a strategy."""
    relations = sample.get("relations", [])
    entities = sample.get("entities", [])
    if not relations or not entities:
        return []

    negatives = []
    rel = relations[0]
    strategy = random.choice(["wrong_relation", "wrong_entity_type", "false_relation"])

    if strategy == "wrong_relation":
        wrong_rels = list(ALLOWED_REL_LABELS - {rel['label']})
        wrong_rel = random.choice(wrong_rels)
        correct_answer = linearize_relations(relations)
        prompt = HARD_NEGATIVE_PROMPTS["re"].format(
            text=sample["text"],
            head=rel["head"], head_type=rel["head_type"],
            relation=wrong_rel,
            tail=rel["tail"], tail_type=rel["tail_type"],
            correct_answer=correct_answer,
        )
    elif strategy == "wrong_entity_type":
        wrong_types = list(ALLOWED_ENTITY_LABELS - {rel['head_type']})
        wrong_head_type = random.choice(wrong_types)
        correct_answer = linearize_relations(relations)
        prompt = HARD_NEGATIVE_PROMPTS["re"].format(
            text=sample["text"],
            head=rel["head"], head_type=wrong_head_type,
            relation=rel["label"],
            tail=rel["tail"], tail_type=rel["tail_type"],
            correct_answer=correct_answer,
        )
    else:  # false_relation
        existing_pairs = {(r['head'], r['tail']) for r in relations}
        entity_texts = [e['text'] for e in entities]
        random.shuffle(entity_texts)
        h, t = entity_texts[0], entity_texts[-1]
        for i in range(len(entity_texts)):
            for j in range(i + 1, len(entity_texts)):
                if (entity_texts[i], entity_texts[j]) not in existing_pairs:
                    h, t = entity_texts[i], entity_texts[j]
                    break
        h_type = next((e['label'] for e in entities if e['text'] == h), "CROP")
        t_type = next((e['label'] for e in entities if e['text'] == t), "CROP")
        wrong_rel = random.choice(list(ALLOWED_REL_LABELS))
        correct_answer = linearize_relations(relations)
        prompt = HARD_NEGATIVE_PROMPTS["re"].format(
            text=sample["text"],
            head=h, head_type=h_type,
            relation=wrong_rel,
            tail=t, tail_type=t_type,
            correct_answer=correct_answer,
        )

    try:
        explanation = client.generate(prompt)
        neg = dict(sample)
        neg["forward_reasoning"] = explanation
        neg["backward_text"] = ""
        neg["backward_pred"] = ""
        neg["is_hard_negative"] = True
        neg["negative_type"] = strategy
        neg["is_consistent"] = False
        negatives.append(neg)
    except Exception as e:
        logger.warning(f"Failed to generate hard negative: {e}")

    return negatives


def augment_sample(client: DeepSeekClient, sample: Dict) -> Dict:
    """Augment a single sample with structured forward reasoning and backward verification."""
    task_type = get_task_type(sample)
    text = sample["text"]
    linearized = sample.get("linearized") or linearize_sample(sample)

    # Step 1: Structured forward evidence (explain gold labels only)
    fwd_prompt = FORWARD_REASONING_PROMPTS[task_type].format(text=text, linearized=linearized)
    forward_reasoning = client.generate(fwd_prompt)

    # Step 2: Backward verification (batch verify all entities/relations in one call)
    if task_type == "ner":
        entities = sample.get("entities", [])
        batch_verify_prompt = f"""You are an expert named entity recognizer in the agricultural/biological domain.

Task: Verify each of the following entity annotations against the text. For each entity, check if it is mentioned in the text and if the type is correct.

Text: {text}

Entities to verify:
{linearized}

For EACH entity, output in EXACTLY this format:

[ENTITY] <entity text>
[TYPE] <type>
[MENTIONED] <Yes or No>
[EVIDENCE] <exact span from text, or "not found">
[TYPE_CORRECT] <Yes or No>
[VERDICT] <CORRECT or INCORRECT>

Process all entities. Do NOT add or remove any."""
    else:
        relations = sample.get("relations", [])
        batch_verify_prompt = f"""You are an expert relation extractor in the agricultural/biological domain.

Task: Verify each of the following relation triples against the text. For each triple, check if both entities are mentioned and if the relation is supported.

Text: {text}

Triples to verify:
{linearized}

For EACH triple, output in EXACTLY this format:

[HEAD] <subject> ([TYPE] <head_type>)
[RELATION] <relation>
[TAIL] <object> ([TYPE] <tail_type>)
[BOTH_MENTIONED] <Yes or No>
[EVIDENCE] <exact span from text, or "not supported">
[RELATION_SUPPORTED] <Yes or No>
[VERDICT] <CORRECT or INCORRECT>

Process all triples. Do NOT add or remove any."""

    verification_result = client.generate(batch_verify_prompt)
    verification_results = [verification_result]

    # Check if all verifications passed
    all_verified = all(check_verification_result(v) for v in verification_results)

    # Step 3: Generate hard negatives
    if task_type == "ner":
        hard_negatives = generate_hard_negatives_ner(sample, client)
    else:
        hard_negatives = generate_hard_negatives_re(sample, client)

    # Build result
    result = dict(sample)
    result["forward_reasoning"] = forward_reasoning
    result["backward_text"] = "\n\n".join(verification_results) if verification_results else ""
    result["backward_pred"] = linearized  # gold labels as backward prediction
    result["backward_reasoning"] = ""
    result["is_consistent"] = all_verified
    result["is_hard_negative"] = False

    return result, hard_negatives


def augment_dataset(
    dataset_path: str,
    output_path: str,
    api_key: str,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-chat",
    temperature: float = 0.8,
    max_tokens: int = 1024,
    resume: bool = True,
    batch_size: int = 10,
):
    data = load_jsonl(dataset_path)
    start_idx = 0
    results = []

    if resume and os.path.exists(output_path):
        results = load_jsonl(output_path)
        # Count unique original texts (not hard negatives) to determine resume point
        processed_texts = {s["text"] for s in results if not s.get("is_hard_negative")}
        # Find the index in data where we left off
        for idx, sample in enumerate(data):
            if sample["text"] not in processed_texts:
                start_idx = idx
                break
        else:
            start_idx = len(data)
        logger.info(f"Resuming from index {start_idx} ({len(processed_texts)} texts already processed, {len(results)} total results)")

    client = DeepSeekClient(api_key=api_key, base_url=base_url, model=model)

    for i in range(start_idx, len(data)):
        sample = data[i]
        try:
            augmented, hard_negatives = augment_sample(client, sample)
            results.append(augmented)
            results.extend(hard_negatives)

            if (i + 1) % batch_size == 0:
                save_augmented(results, output_path)
                logger.info(f"Processed {i + 1}/{len(data)}, saved checkpoint ({len(results)} total with negatives)")

            if (i + 1) % 100 == 0:
                stats = client.get_stats()
                logger.info(f"Stats: {stats}")

        except Exception as e:
            logger.error(f"Error processing sample {i}: {e}")
            result = dict(sample)
            result["forward_reasoning"] = ""
            result["backward_text"] = ""
            result["backward_pred"] = ""
            result["backward_reasoning"] = ""
            result["is_consistent"] = False
            result["is_hard_negative"] = False
            results.append(result)

    save_augmented(results, output_path)
    stats = client.get_stats()
    logger.info(f"Done. Total: {len(results)}, Stats: {stats}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com")
    parser.add_argument("--model", type=str, default="deepseek-chat")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--resume", type=bool, default=True)
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY not set")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    augment_dataset(
        dataset_path=args.dataset_path,
        output_path=args.output_path,
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        resume=args.resume,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
