#!/usr/bin/env python3
"""Fast evaluation using transformers batch inference.

This script optimizes the evaluation by:
1. Batching NER predictions
2. Batching RE pair predictions
3. Using efficient batch generation

Usage:
    python methods/pair_re/evaluate_stage2_pair_re_fast.py \
        --model_path artifacts/checkpoints/pair_re/stage2_pair_re_gold_only_qwen3_4b/final \
        --test_path dataset/test.json \
        --schema_path methods/pair_re/schema_sprd_stage1_simple_v6.json \
        --output_dir artifacts/evals/pair_re/eval_stage2_pair_re_gold_only_qwen3_4b_fast \
        --batch_size 16 \
        --max_samples 100
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig

from stage2_pair_re_protocol import (
    NO_RELATION,
    build_candidates,
    build_ner_prompt,
    build_re_pair_prompt,
    entity_key,
    enumerate_directed_pairs,
    extract_json_object,
    gold_labels_by_pair,
    load_records,
    load_schema,
    prf,
    relation_key,
    resolve_ner_payload,
    resolve_re_pair_payload,
    resolved_entities_to_candidates,
    single_pair_label,
    source_id_for_sample,
    validate_raw_sample,
)

LOGGER = logging.getLogger("evaluate_stage2_pair_re_fast")


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(value)


def configure_logging(output_dir: str, level: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(output_dir) / "evaluate.log", encoding="utf-8"),
        ],
        force=True,
    )


def load_model_and_tokenizer(args: argparse.Namespace):
    """Load model and tokenizer, supporting LoRA adapters."""
    model_path = Path(args.model_path)
    adapter = (model_path / "adapter_config.json").exists()

    load_kwargs = {
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if args.dtype == "bf16":
        load_kwargs["torch_dtype"] = torch.bfloat16
    elif args.dtype == "fp16":
        load_kwargs["torch_dtype"] = torch.float16

    if adapter:
        peft_config = PeftConfig.from_pretrained(str(model_path))
        base_path = args.base_model_name or peft_config.base_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), use_fast=False, trust_remote_code=args.trust_remote_code
        )
        base_model = AutoModelForCausalLM.from_pretrained(base_path, **load_kwargs)
        if len(tokenizer) != base_model.get_input_embeddings().weight.shape[0]:
            base_model.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(base_model, str(model_path))
        LOGGER.info("Loaded adapter %s over %s", model_path, base_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), use_fast=False, trust_remote_code=args.trust_remote_code
        )
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
        LOGGER.info("Loaded full/merged model %s", model_path)

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer requires pad_token or eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, tokenizer, device


def prompt_for_model(tokenizer, prompt: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return prompt
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return prompt


def generate_batch(
    model,
    tokenizer,
    prompts: Sequence[str],
    device: torch.device,
    max_new_tokens: int,
    batch_size: int,
) -> List[str]:
    """Generate texts in batches for efficiency."""
    if not prompts:
        return []

    all_outputs = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}

        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Remove input tokens
        completions = generated[:, encoded["input_ids"].shape[1]:]
        outputs = tokenizer.batch_decode(completions, skip_special_tokens=True)
        all_outputs.extend(outputs)

    return all_outputs


def load_raw_samples(path: str, max_samples: Optional[int]) -> List[Dict[str, Any]]:
    samples = load_records(path)
    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]
    errors: List[str] = []
    for index, sample in enumerate(samples):
        errors.extend(validate_raw_sample(sample, index))
    if errors:
        raise ValueError("Invalid raw evaluation data:\n" + "\n".join(errors[:50]))
    return samples


def evaluate_local(
    samples: Sequence[Dict[str, Any]],
    schema: Dict[str, Dict[str, str]],
    model,
    tokenizer,
    device: torch.device,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    use_chat_template = args.use_chat_template

    # Prepare all NER prompts
    ner_prompts = [
        prompt_for_model(tokenizer, build_ner_prompt(sample["text"], schema), use_chat_template)
        for sample in samples
    ]

    # Batch generate NER predictions
    LOGGER.info("Generating NER predictions for %d samples...", len(samples))
    ner_outputs = generate_batch(
        model, tokenizer, ner_prompts, device,
        max_new_tokens=args.ner_max_new_tokens,
        batch_size=args.batch_size,
    )

    rows: List[Dict[str, Any]] = []
    all_re_prompts = []
    all_re_metadata = []  # (sample_idx, pair_type, head, tail)

    # Process NER results and prepare RE prompts
    for idx, (sample, ner_raw) in enumerate(zip(samples, ner_outputs)):
        ner_payload = extract_json_object(ner_raw)
        ner_entities, ner_errors = resolve_ner_payload(sample["text"], ner_payload)
        predicted_candidates = resolved_entities_to_candidates(sample["text"], ner_entities)
        gold_candidates = build_candidates(sample)

        # Prepare Oracle RE prompts
        oracle_pairs = enumerate_directed_pairs(gold_candidates)
        for head, tail in oracle_pairs:
            prompt = prompt_for_model(
                tokenizer,
                build_re_pair_prompt(sample["text"], head, tail, schema),
                use_chat_template,
            )
            all_re_prompts.append(prompt)
            all_re_metadata.append((idx, "oracle", head, tail))

        # Prepare End-to-End RE prompts
        e2e_pairs = enumerate_directed_pairs(predicted_candidates)
        for head, tail in e2e_pairs:
            prompt = prompt_for_model(
                tokenizer,
                build_re_pair_prompt(sample["text"], head, tail, schema),
                use_chat_template,
            )
            all_re_prompts.append(prompt)
            all_re_metadata.append((idx, "end_to_end", head, tail))

        rows.append({
            "source_id": source_id_for_sample(sample, int(sample.get("__raw_index", 0))),
            "raw_index": int(sample.get("__raw_index", 0)),
            "source_text": sample["text"],
            "gold_entities": sample.get("entities", []),
            "gold_relations": sample.get("relations", []),
            "ner_raw_prediction": ner_raw,
            "ner_payload": ner_payload,
            "ner_resolved_entities": ner_entities,
            "ner_errors": ner_errors,
            "oracle_candidates": gold_candidates,
            "predicted_candidates": predicted_candidates,
            "oracle_re_resolved_relations": [],
            "oracle_pair_total": len(oracle_pairs),
            "oracle_pair_non_null_predictions": 0,
            "oracle_pair_invalid_outputs": 0,
            "oracle_pair_json_valid": 0,
            "oracle_pair_predictions": [],
            "oracle_confusion": {},
            "end_to_end_re_resolved_relations": [],
            "end_to_end_pair_total": len(e2e_pairs),
            "end_to_end_pair_non_null_predictions": 0,
            "end_to_end_pair_invalid_outputs": 0,
            "end_to_end_pair_json_valid": 0,
            "end_to_end_pair_predictions": [],
        })

    # Batch generate all RE predictions
    LOGGER.info("Generating RE predictions for %d pairs...", len(all_re_prompts))
    re_outputs = generate_batch(
        model, tokenizer, all_re_prompts, device,
        max_new_tokens=args.re_max_new_tokens,
        batch_size=args.batch_size * 4,  # RE prompts are shorter, can use larger batch
    )

    # Process RE results
    for (sample_idx, pair_type, head, tail), raw_output in zip(all_re_metadata, re_outputs):
        payload = extract_json_object(raw_output)
        resolved_relation, errors = resolve_re_pair_payload(payload, head, tail, schema)
        predicted_label = (
            str(payload.get("label"))
            if isinstance(payload, dict) and isinstance(payload.get("label"), str)
            else "__INVALID__"
        )

        row = rows[sample_idx]
        if pair_type == "oracle":
            if errors:
                row["oracle_pair_invalid_outputs"] += 1
                predicted_label = "__INVALID__"
            if resolved_relation is not None:
                row["oracle_re_resolved_relations"].append(resolved_relation)
                row["oracle_pair_non_null_predictions"] += 1
            row["oracle_pair_json_valid"] += int(payload is not None)

            gold_label = None
            pair_key = (str(head["id"]), str(tail["id"]))
            gold_by_pair = gold_labels_by_pair(samples[sample_idx], row["oracle_candidates"])
            gold_label = single_pair_label(
                gold_by_pair.get(pair_key, set()),
                source_id_for_sample(samples[sample_idx], int(samples[sample_idx].get("__raw_index", 0))),
                pair_key[0],
                pair_key[1],
            )

            row["oracle_pair_predictions"].append({
                "head": {"id": head["id"], "text": head["text"], "label": head["label"], "occurrence": head["occurrence"]},
                "tail": {"id": tail["id"], "text": tail["text"], "label": tail["label"], "occurrence": tail["occurrence"]},
                "gold_label": gold_label,
                "raw_prediction": raw_output,
                "parsed_prediction": payload,
                "predicted_label": predicted_label,
                "resolved_relation": resolved_relation,
                "errors": errors,
            })
        else:  # end_to_end
            if errors:
                row["end_to_end_pair_invalid_outputs"] += 1
            if resolved_relation is not None:
                row["end_to_end_re_resolved_relations"].append(resolved_relation)
                row["end_to_end_pair_non_null_predictions"] += 1
            row["end_to_end_pair_json_valid"] += int(payload is not None)

    # Compute confusion matrices
    for row in rows:
        confusion = Counter()
        for pred in row["oracle_pair_predictions"]:
            gold_label = pred["gold_label"]
            predicted_label = pred["predicted_label"]
            confusion[(gold_label, predicted_label)] += 1
        row["oracle_confusion"] = {f"{gold} -> {pred}": count for (gold, pred), count in confusion.items()}

    return rows


def add_counts(
    counter: Counter,
    predicted: Sequence[Dict[str, Any]],
    gold: Sequence[Dict[str, Any]],
    key_fn,
) -> Tuple[Set[Tuple[Any, ...]], Set[Tuple[Any, ...]], Set[Tuple[Any, ...]]]:
    predicted_set = {key_fn(item) for item in predicted}
    gold_set = {key_fn(item) for item in gold}
    tp = predicted_set & gold_set
    fp = predicted_set - gold_set
    fn = gold_set - predicted_set
    counter["tp"] += len(tp)
    counter["fp"] += len(fp)
    counter["fn"] += len(fn)
    return tp, fp, fn


def score_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    totals = {"ner": Counter(), "oracle_re": Counter(), "end_to_end_re": Counter()}
    entity_labels: Dict[str, Counter] = defaultdict(Counter)
    oracle_labels: Dict[str, Counter] = defaultdict(Counter)
    e2e_labels: Dict[str, Counter] = defaultdict(Counter)
    oracle_confusion = Counter()
    errors: List[Dict[str, Any]] = []
    ner_json_valid = 0
    oracle_pair_total = oracle_pair_json_valid = oracle_non_null = 0
    e2e_pair_total = e2e_pair_json_valid = e2e_non_null = 0

    for row in rows:
        ner_json_valid += int(row.get("ner_payload") is not None)
        oracle_pair_total += int(row["oracle_pair_total"])
        oracle_pair_json_valid += int(row["oracle_pair_json_valid"])
        oracle_non_null += int(row["oracle_pair_non_null_predictions"])
        e2e_pair_total += int(row["end_to_end_pair_total"])
        e2e_pair_json_valid += int(row["end_to_end_pair_json_valid"])
        e2e_non_null += int(row["end_to_end_pair_non_null_predictions"])
        for key, count in row.get("oracle_confusion", {}).items():
            oracle_confusion[key] += count

        ner_tp, ner_fp, ner_fn = add_counts(
            totals["ner"], row["ner_resolved_entities"], row["gold_entities"], entity_key
        )
        oracle_tp, oracle_fp, oracle_fn = add_counts(
            totals["oracle_re"], row["oracle_re_resolved_relations"], row["gold_relations"], relation_key
        )
        e2e_tp, e2e_fp, e2e_fn = add_counts(
            totals["end_to_end_re"], row["end_to_end_re_resolved_relations"], row["gold_relations"], relation_key
        )

        for predicted, gold, store, key_fn, label_position in (
            (row["ner_resolved_entities"], row["gold_entities"], entity_labels, entity_key, 3),
            (row["oracle_re_resolved_relations"], row["gold_relations"], oracle_labels, relation_key, 4),
            (row["end_to_end_re_resolved_relations"], row["gold_relations"], e2e_labels, relation_key, 4),
        ):
            pset = {key_fn(item) for item in predicted}
            gset = {key_fn(item) for item in gold}
            for label in {item[label_position] for item in pset | gset}:
                p = {item for item in pset if item[label_position] == label}
                g = {item for item in gset if item[label_position] == label}
                store[label]["tp"] += len(p & g)
                store[label]["fp"] += len(p - g)
                store[label]["fn"] += len(g - p)

        if ner_fp or ner_fn or oracle_fp or oracle_fn or e2e_fp or e2e_fn:
            errors.append(row)

    sample_count = max(len(rows), 1)
    metrics = {
        "protocol": "stage2_pair_re_v1_fast",
        "num_raw_test_samples": len(rows),
        "ner_json_valid_rate": round(ner_json_valid / sample_count, 6),
        "oracle_pair_json_valid_rate": round(oracle_pair_json_valid / max(oracle_pair_total, 1), 6),
        "end_to_end_pair_json_valid_rate": round(e2e_pair_json_valid / max(e2e_pair_total, 1), 6),
        "oracle_pair_total": oracle_pair_total,
        "oracle_pair_non_null_predictions": oracle_non_null,
        "end_to_end_pair_total": e2e_pair_total,
        "end_to_end_pair_non_null_predictions": e2e_non_null,
        "entity_micro": prf(**totals["ner"]),
        "oracle_relation_micro": prf(**totals["oracle_re"]),
        "end_to_end_relation_micro": prf(**totals["end_to_end_re"]),
        "per_entity_type": {
            label: prf(**counter) for label, counter in sorted(entity_labels.items())
        },
        "per_oracle_relation_type": {
            label: prf(**counter) for label, counter in sorted(oracle_labels.items())
        },
        "per_end_to_end_relation_type": {
            label: prf(**counter) for label, counter in sorted(e2e_labels.items())
        },
        "oracle_pair_confusion_matrix": dict(sorted(oracle_confusion.items())),
    }
    return {"metrics": metrics, "predictions": list(rows), "errors": errors}


def save_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fast evaluation using transformers batch inference."
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model_name", default=None)
    parser.add_argument("--test_path", required=True, help="Raw gold test JSON/JSONL")
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_input_length", type=int, default=2048)
    parser.add_argument("--ner_max_new_tokens", type=int, default=512)
    parser.add_argument("--re_max_new_tokens", type=int, default=32)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--trust_remote_code", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--use_chat_template", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(args.output_dir, args.log_level)

    schema = load_schema(args.schema_path)
    samples = load_raw_samples(args.test_path, args.max_samples)
    indexed_samples = [dict(sample, __raw_index=index) for index, sample in enumerate(samples)]
    LOGGER.info("Evaluating %d samples", len(indexed_samples))

    model, tokenizer, device = load_model_and_tokenizer(args)

    rows = evaluate_local(indexed_samples, schema, model, tokenizer, device, args)

    result = score_rows(rows)
    output = Path(args.output_dir)
    save_json(result["metrics"], output / "test_metrics.json")
    save_json(result["predictions"], output / "test_predictions.json")
    save_json(result["errors"], output / "test_errors.json")
    save_json({
        "protocol": "stage2_pair_re_v1_fast",
        "model_path": args.model_path,
        "test_path": args.test_path,
        "schema_path": args.schema_path,
        "metrics": result["metrics"],
    }, output / "test_report.json")
    LOGGER.info("Metrics: %s", json.dumps(result["metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
