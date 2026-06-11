#!/usr/bin/env python3
"""Evaluate schema-guided Set-RE models.

The model runs two generation tasks:
- NER: text -> entity set
- Set-RE: text + entity candidates -> positive relation set

Oracle RE uses gold entities. End-to-end RE uses predicted entities. No entity
pair enumeration is performed.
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
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

from stage2_pair_re_protocol import (
    build_candidates,
    build_ner_prompt,
    build_re_set_prompt,
    entity_key,
    extract_json_object,
    load_records,
    load_schema,
    prf,
    relation_key,
    resolve_ner_payload,
    resolve_re_payload,
    resolved_entities_to_candidates,
    source_id_for_sample,
    validate_raw_sample,
)

try:
    from peft import PeftConfig, PeftModel
except ImportError:
    PeftConfig = None
    PeftModel = None


LOGGER = logging.getLogger("evaluate_stage2_set_re")


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(value)


def init_distributed(backend: str) -> Tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
    return rank, local_rank, world_size


def configure_logging(output_dir: str, rank: int, level: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    filename = "evaluate.log" if rank == 0 else f"evaluate_rank{rank}.log"
    logging.basicConfig(
        level=getattr(logging, level),
        format=f"%(asctime)s - rank={rank} - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(output_dir) / filename, encoding="utf-8"),
        ],
        force=True,
    )


def resolve_dtype(dtype: str) -> Optional[torch.dtype]:
    if dtype == "auto":
        return torch.float16 if torch.cuda.is_available() else None
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]


def load_model_and_tokenizer(args: argparse.Namespace, local_rank: int):
    model_path = Path(args.model_path)
    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    dtype = resolve_dtype(args.dtype)
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation

    if (model_path / "adapter_config.json").exists():
        if PeftConfig is None or PeftModel is None:
            raise ImportError("PEFT is required to evaluate LoRA adapters.")
        peft_config = PeftConfig.from_pretrained(str(model_path))
        base_path = args.base_model_name or peft_config.base_model_name_or_path
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=False, trust_remote_code=args.trust_remote_code)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_path, use_fast=False, trust_remote_code=args.trust_remote_code)
        base_model = AutoModelForCausalLM.from_pretrained(base_path, **load_kwargs)
        if len(tokenizer) != base_model.get_input_embeddings().weight.shape[0]:
            base_model.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(base_model, str(model_path))
        LOGGER.info("Loaded adapter %s over %s", model_path, base_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=False, trust_remote_code=args.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
        LOGGER.info("Loaded model %s", model_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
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


def generate_texts(model, tokenizer, prompts: Sequence[str], args: argparse.Namespace, device: torch.device, max_new_tokens: int) -> List[str]:
    outputs: List[str] = []
    for start in range(0, len(prompts), args.batch_size):
        batch = [prompt_for_model(tokenizer, prompt, args.use_chat_template) for prompt in prompts[start:start + args.batch_size]]
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_length,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=args.num_beams,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = generated[:, encoded["input_ids"].shape[1]:]
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return outputs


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


def predict_relations(text: str, candidates: Sequence[Dict[str, Any]], schema: Dict[str, Dict[str, str]], model, tokenizer, args, device) -> Dict[str, Any]:
    prompt = build_re_set_prompt(text, candidates, schema)
    raw = generate_texts(model, tokenizer, [prompt], args, device, args.re_max_new_tokens)[0]
    payload = extract_json_object(raw)
    relations, errors = resolve_re_payload(payload, candidates)
    allowed = set(schema["relation_types"])
    filtered: List[Dict[str, Any]] = []
    seen: Set[Tuple[Any, ...]] = set()
    for relation in relations:
        if relation["label"] not in allowed:
            errors.append(f"unsupported label: {relation['label']}")
            continue
        if relation["head_start"] == relation["tail_start"] and relation["head_end"] == relation["tail_end"]:
            errors.append("relation has identical head and tail span")
            continue
        key = relation_key(relation)
        if key not in seen:
            seen.add(key)
            filtered.append(relation)
    return {"raw": raw, "payload": payload, "relations": filtered, "errors": errors}


def evaluate_local(samples: Sequence[Dict[str, Any]], schema: Dict[str, Dict[str, str]], model, tokenizer, args, device) -> List[Dict[str, Any]]:
    ner_prompts = [build_ner_prompt(sample["text"], schema) for sample in samples]
    ner_outputs = generate_texts(model, tokenizer, ner_prompts, args, device, args.ner_max_new_tokens)
    rows: List[Dict[str, Any]] = []
    for sample, ner_raw in zip(samples, ner_outputs):
        ner_payload = extract_json_object(ner_raw)
        ner_entities, ner_errors = resolve_ner_payload(sample["text"], ner_payload)
        gold_candidates = build_candidates(sample)
        predicted_candidates = resolved_entities_to_candidates(sample["text"], ner_entities)
        oracle = predict_relations(sample["text"], gold_candidates, schema, model, tokenizer, args, device)
        e2e = predict_relations(sample["text"], predicted_candidates, schema, model, tokenizer, args, device)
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
            "oracle_re_raw_prediction": oracle["raw"],
            "oracle_re_payload": oracle["payload"],
            "oracle_re_resolved_relations": oracle["relations"],
            "oracle_re_errors": oracle["errors"],
            "end_to_end_re_raw_prediction": e2e["raw"],
            "end_to_end_re_payload": e2e["payload"],
            "end_to_end_re_resolved_relations": e2e["relations"],
            "end_to_end_re_errors": e2e["errors"],
        })
    return rows


def add_counts(counter: Counter, predicted: Sequence[Dict[str, Any]], gold: Sequence[Dict[str, Any]], key_fn) -> Tuple[Set[Tuple[Any, ...]], Set[Tuple[Any, ...]], Set[Tuple[Any, ...]]]:
    predicted_set = {key_fn(item) for item in predicted}
    gold_set = {key_fn(item) for item in gold}
    tp, fp, fn = predicted_set & gold_set, predicted_set - gold_set, gold_set - predicted_set
    counter["tp"] += len(tp)
    counter["fp"] += len(fp)
    counter["fn"] += len(fn)
    return tp, fp, fn


def score_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    totals = {"ner": Counter(), "oracle_re": Counter(), "end_to_end_re": Counter()}
    entity_labels: Dict[str, Counter] = defaultdict(Counter)
    oracle_labels: Dict[str, Counter] = defaultdict(Counter)
    e2e_labels: Dict[str, Counter] = defaultdict(Counter)
    errors: List[Dict[str, Any]] = []
    ner_json_valid = oracle_json_valid = e2e_json_valid = 0
    for row in rows:
        ner_json_valid += int(row["ner_payload"] is not None)
        oracle_json_valid += int(row["oracle_re_payload"] is not None)
        e2e_json_valid += int(row["end_to_end_re_payload"] is not None)
        ner_tp, ner_fp, ner_fn = add_counts(totals["ner"], row["ner_resolved_entities"], row["gold_entities"], entity_key)
        oracle_tp, oracle_fp, oracle_fn = add_counts(totals["oracle_re"], row["oracle_re_resolved_relations"], row["gold_relations"], relation_key)
        e2e_tp, e2e_fp, e2e_fn = add_counts(totals["end_to_end_re"], row["end_to_end_re_resolved_relations"], row["gold_relations"], relation_key)
        for predicted, gold, store, key_fn, label_position in (
            (row["ner_resolved_entities"], row["gold_entities"], entity_labels, entity_key, 3),
            (row["oracle_re_resolved_relations"], row["gold_relations"], oracle_labels, relation_key, 4),
            (row["end_to_end_re_resolved_relations"], row["gold_relations"], e2e_labels, relation_key, 4),
        ):
            pset, gset = {key_fn(item) for item in predicted}, {key_fn(item) for item in gold}
            for label in {item[label_position] for item in pset | gset}:
                p = {item for item in pset if item[label_position] == label}
                g = {item for item in gset if item[label_position] == label}
                store[label]["tp"] += len(p & g)
                store[label]["fp"] += len(p - g)
                store[label]["fn"] += len(g - p)
        if ner_fp or ner_fn or oracle_fp or oracle_fn or e2e_fp or e2e_fn:
            errors.append(row)
    n = max(len(rows), 1)
    metrics = {
        "protocol": "schema_set_re_v1",
        "num_raw_test_samples": len(rows),
        "ner_json_valid_rate": round(ner_json_valid / n, 6),
        "oracle_re_json_valid_rate": round(oracle_json_valid / n, 6),
        "end_to_end_re_json_valid_rate": round(e2e_json_valid / n, 6),
        "entity_micro": prf(**totals["ner"]),
        "oracle_relation_micro": prf(**totals["oracle_re"]),
        "end_to_end_relation_micro": prf(**totals["end_to_end_re"]),
        "per_entity_type": {label: prf(**counter) for label, counter in sorted(entity_labels.items())},
        "per_oracle_relation_type": {label: prf(**counter) for label, counter in sorted(oracle_labels.items())},
        "per_end_to_end_relation_type": {label: prf(**counter) for label, counter in sorted(e2e_labels.items())},
    }
    return {"metrics": metrics, "predictions": list(rows), "errors": errors}


def save_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate schema-guided Set-RE.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model_name", default=None)
    parser.add_argument("--test_path", required=True)
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_input_length", type=int, default=2048)
    parser.add_argument("--ner_max_new_tokens", type=int, default=512)
    parser.add_argument("--re_max_new_tokens", type=int, default=512)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="fp16")
    parser.add_argument("--trust_remote_code", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--attn_implementation", default=None)
    parser.add_argument("--use_chat_template", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--distributed_backend", choices=["nccl", "gloo"], default="nccl")
    parser.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rank, local_rank, world_size = init_distributed(args.distributed_backend)
    configure_logging(args.output_dir, rank, args.log_level)
    schema = load_schema(args.schema_path)
    samples = load_raw_samples(args.test_path, args.max_samples)
    indexed_samples = [dict(sample, __raw_index=index) for index, sample in enumerate(samples)]
    local_samples = indexed_samples[rank::world_size]
    LOGGER.info("Rank evaluates %d/%d raw samples", len(local_samples), len(samples))
    model, tokenizer, device = load_model_and_tokenizer(args, local_rank)
    local_rows = evaluate_local(local_samples, schema, model, tokenizer, args, device)
    if world_size > 1:
        gathered: List[Optional[List[Dict[str, Any]]]] = [None] * world_size
        dist.all_gather_object(gathered, local_rows)
        rows = [row for shard in gathered for row in (shard or [])] if rank == 0 else []
    else:
        rows = local_rows
    if rank == 0:
        rows.sort(key=lambda row: row["raw_index"])
        result = score_rows(rows)
        output = Path(args.output_dir)
        save_json(result["metrics"], output / "test_metrics.json")
        save_json(result["predictions"], output / "test_predictions.json")
        save_json(result["errors"], output / "test_errors.json")
        save_json({
            "protocol": "schema_set_re_v1",
            "model_path": args.model_path,
            "test_path": args.test_path,
            "schema_path": args.schema_path,
            "world_size": world_size,
            "metrics": result["metrics"],
        }, output / "test_report.json")
        LOGGER.info("Metrics: %s", json.dumps(result["metrics"], ensure_ascii=False))
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
