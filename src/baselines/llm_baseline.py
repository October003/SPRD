"""DeepSeek/GPT Zero-shot and Few-shot Baseline for NER and RE.

Usage:
    # Zero-shot NER
    python -m src.baselines.llm_baseline --task ner --mode zero_shot

    # Few-shot NER (5 examples)
    python -m src.baselines.llm_baseline --task ner --mode few_shot --num_shots 5

    # Zero-shot RE
    python -m src.baselines.llm_baseline --task re --mode zero_shot

    # Few-shot RE
    python -m src.baselines.llm_baseline --task re --mode few_shot --num_shots 5
"""

import os
import sys
import json
import argparse
import logging
import time
import re
from typing import List, Dict

_project_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _project_root)
sys.path.insert(0, os.path.join(_project_root, "src"))

from src.baselines.data_utils import load_json, ENTITY_TYPES, RELATION_TYPES
from src.metrics import compute_metrics_ner, compute_metrics_re
from src.data_loader import parse_entities, parse_relations

logger = logging.getLogger(__name__)


def get_deepseek_client(api_key: str = None, base_url: str = None):
    """Initialize DeepSeek API client."""
    from openai import OpenAI
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    return OpenAI(api_key=api_key, base_url=base_url)


def call_llm(client, prompt: str, model: str = "deepseek-chat", temperature: float = 0.0, max_tokens: int = 2048) -> str:
    """Call LLM API."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"API call failed: {e}")
        return ""


def build_ner_prompt(text: str, mode: str = "zero_shot", examples: List[Dict] = None) -> str:
    """Build NER prompt."""
    entity_types_str = ", ".join(ENTITY_TYPES)

    if mode == "zero_shot":
        return f"""Extract all entities from the following text. Entity types: {entity_types_str}

Output format: [E] entity_text [T] entity_type
Multiple entities separated by spaces.

Text: {text}

Entities:"""
    else:  # few_shot
        examples_str = ""
        if examples:
            for ex in examples[:3]:
                ent_str = " ".join([f"[E] {e['text']} [T] {e['label']}" for e in ex.get("entities", [])])
                examples_str += f"Text: {ex['text']}\nEntities: {ent_str}\n\n"

        return f"""Extract all entities from the following text. Entity types: {entity_types_str}

Output format: [E] entity_text [T] entity_type
Multiple entities separated by spaces.

Examples:
{examples_str}
Text: {text}

Entities:"""


def build_re_prompt(text: str, entities: List[Dict], mode: str = "zero_shot", examples: List[Dict] = None) -> str:
    """Build RE prompt (pipeline mode with gold entities)."""
    rel_types_str = ", ".join(RELATION_TYPES)
    entity_str = ", ".join([f"{e['text']} ({e['label']})" for e in entities])

    if mode == "zero_shot":
        return f"""Given the text and entities below, extract all relations between entities. Relation types: {rel_types_str}

Output format: [H] head_entity [T] head_type [R] relation [O] tail_entity [T] tail_type

Text: {text}
Entities: {entity_str}

Relations:"""
    else:  # few_shot
        examples_str = ""
        if examples:
            for ex in examples[:3]:
                ent_str = ", ".join([f"{e['text']} ({e['label']})" for e in ex.get("entities", [])])
                rel_str = " ".join([f"[H] {r['head']} [T] {r['head_type']} [R] {r['label']} [O] {r['tail']} [T] {r['tail_type']}" for r in ex.get("relations", [])])
                examples_str += f"Text: {ex['text']}\nEntities: {ent_str}\nRelations: {rel_str}\n\n"

        return f"""Given the text and entities below, extract all relations between entities. Relation types: {rel_types_str}

Output format: [H] head_entity [T] head_type [R] relation [O] tail_entity [T] tail_type

Examples:
{examples_str}
Text: {text}
Entities: {entity_str}

Relations:"""


def evaluate_ner(client, test_data: List[Dict], mode: str, examples: List[Dict],
                 model: str, temperature: float) -> Dict:
    """Evaluate NER using LLM."""
    all_preds = []
    all_labels = []
    total_tokens = 0
    total_time = 0

    for i, sample in enumerate(test_data):
        prompt = build_ner_prompt(sample["text"], mode, examples)

        start = time.time()
        response = call_llm(client, prompt, model, temperature)
        elapsed = time.time() - start
        total_time += elapsed

        # Parse response
        pred_entities = parse_entities(response)
        all_preds.extend(pred_entities)
        all_labels.extend(sample.get("entities", []))

        if (i + 1) % 50 == 0:
            logger.info(f"Processed {i+1}/{len(test_data)} samples")

    results = compute_metrics_ner(all_preds, all_labels)
    results["avg_time_per_sample"] = total_time / len(test_data)
    results["total_samples"] = len(test_data)
    return results


def evaluate_re(client, test_data: List[Dict], mode: str, examples: List[Dict],
                model: str, temperature: float) -> Dict:
    """Evaluate RE using LLM (pipeline mode with gold entities)."""
    all_preds = []
    all_labels = []
    total_time = 0

    for i, sample in enumerate(test_data):
        if not sample.get("relations"):
            continue

        entities = sample.get("entities", [])
        prompt = build_re_prompt(sample["text"], entities, mode, examples)

        start = time.time()
        response = call_llm(client, prompt, model, temperature)
        elapsed = time.time() - start
        total_time += elapsed

        # Parse response
        pred_relations = parse_relations(response)
        all_preds.extend(pred_relations)
        all_labels.extend(sample.get("relations", []))

        if (i + 1) % 50 == 0:
            logger.info(f"Processed {i+1}/{len(test_data)} samples")

    # Format for metrics
    pred_strs = []
    for r in all_preds:
        pred_strs.append(f"[H] {r.get('head', '')} [T] {r.get('head_type', '')} [R] {r.get('label', '')} [O] {r.get('tail', '')} [T] {r.get('tail_type', '')}")

    gold_strs = []
    for r in all_labels:
        gold_strs.append(f"[H] {r['head']} [T] {r['head_type']} [R] {r['label']} [O] {r['tail']} [T] {r['tail_type']}")

    results = compute_metrics_re([" ".join(pred_strs)], [" ".join(gold_strs)])
    results["avg_time_per_sample"] = total_time / len(test_data) if test_data else 0
    results["total_samples"] = len(test_data)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, choices=["ner", "re"])
    parser.add_argument("--mode", type=str, required=True, choices=["zero_shot", "few_shot"])
    parser.add_argument("--num_shots", type=int, default=5)
    parser.add_argument("--model", type=str, default="deepseek-chat")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--train_path", type=str, default="dataset/train.json")
    parser.add_argument("--test_path", type=str, default="dataset/test.json")
    parser.add_argument("--output_dir", type=str, default="output_baselines")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # Load data
    train_data = load_json(args.train_path)
    test_data = load_json(args.test_path)

    # Select examples for few-shot
    examples = []
    if args.mode == "few_shot":
        if args.task == "ner":
            examples = [s for s in train_data if s.get("entities")][:args.num_shots]
        else:
            examples = [s for s in train_data if s.get("relations")][:args.num_shots]

    # Initialize client
    client = get_deepseek_client(args.api_key, args.base_url)

    # Evaluate
    logger.info(f"Evaluating {args.task} with {args.mode} mode using {args.model}")

    if args.task == "ner":
        results = evaluate_ner(client, test_data, args.mode, examples, args.model, args.temperature)
    else:
        results = evaluate_re(client, test_data, args.mode, examples, args.model, args.temperature)

    logger.info(f"Results: {results}")

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    filename = f"llm_{args.task}_{args.mode}.json"
    with open(os.path.join(args.output_dir, filename), "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {os.path.join(args.output_dir, filename)}")


if __name__ == "__main__":
    main()
