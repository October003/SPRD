#!/usr/bin/env python3
"""Evaluate Stage-2 Grounded-ID V1 on raw gold test data.

Reports three distinct quantities:
1. NER mention-level exact F1: model predicts text/label/occurrence; offsets are restored in code.
2. Oracle RE F1: relation model receives GOLD entity candidates.
3. End-to-End RE F1: relation model receives entities predicted by the NER phase.

The script supports torchrun data parallelism: each GPU loads one complete model
replica, evaluates a disjoint shard of raw test samples, and rank 0 aggregates
predictions and metrics.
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
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from stage2_v2_protocol import (
    build_candidates,
    build_ner_prompt,
    build_re_prompt,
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

LOGGER = logging.getLogger("evaluate_stage2_v2")


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    norm = str(value).strip().lower()
    if norm in {"true", "1", "yes", "y", "on"}:
        return True
    if norm in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(value)


def distributed_environment() -> Tuple[int, int, int]:
    return int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def init_distributed(backend: str) -> Tuple[int, int, int]:
    rank, local_rank, world_size = distributed_environment()
    if world_size > 1:
        if not torch.cuda.is_available():
            raise RuntimeError("torchrun data parallel evaluation requires CUDA")
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
    return rank, local_rank, world_size


def configure_logging(output_dir: str, level: str, rank: int) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    filename = "evaluate.log" if rank == 0 else f"evaluate_rank{rank}.log"
    logging.basicConfig(
        level=getattr(logging, level),
        format=f"%(asctime)s - rank={rank} - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(Path(output_dir) / filename, encoding="utf-8")],
        force=True,
    )


def resolve_dtype(dtype: str) -> Optional[torch.dtype]:
    if dtype == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16 if torch.cuda.is_available() else None
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]


def load_model_and_tokenizer(args: argparse.Namespace, local_rank: int, world_size: int):
    model_path = Path(args.model_path)
    adapter = (model_path / "adapter_config.json").exists()
    model_cls = AutoModelForCausalLM if args.model_type == "causal" else AutoModelForSeq2SeqLM
    load_kwargs: Dict[str, Any] = {"trust_remote_code": args.trust_remote_code, "low_cpu_mem_usage": True}
    dtype = resolve_dtype(args.dtype)
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation
    if args.device_map:
        if world_size > 1:
            raise ValueError("Do not pass --device_map under torchrun data parallel evaluation")
        load_kwargs["device_map"] = args.device_map
    if adapter:
        if PeftConfig is None or PeftModel is None:
            raise ImportError("Evaluating a LoRA adapter requires peft")
        config = PeftConfig.from_pretrained(args.model_path)
        base_path = args.base_model_name or config.base_model_name_or_path
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False, trust_remote_code=args.trust_remote_code)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_path, use_fast=False, trust_remote_code=args.trust_remote_code)
        base = model_cls.from_pretrained(base_path, **load_kwargs)
        model = PeftModel.from_pretrained(base, args.model_path)
        LOGGER.info("Loaded adapter %s over %s", args.model_path, base_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False, trust_remote_code=args.trust_remote_code)
        model = model_cls.from_pretrained(args.model_path, **load_kwargs)
        LOGGER.info("Loaded full/merged model %s", args.model_path)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer needs pad_token or eos_token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" if args.model_type == "causal" else "right"
    if not args.device_map:
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        model.to(device)
    else:
        device = next(model.parameters()).device
    model.eval()
    return model, tokenizer, device


def prompt_for_model(tokenizer, prompt: str, causal: bool, use_chat_template: bool) -> str:
    if not causal or not use_chat_template:
        return prompt
    try:
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt


def generate_texts(model, tokenizer, prompts: Sequence[str], args: argparse.Namespace, device: torch.device) -> List[str]:
    results: List[str] = []
    causal = args.model_type == "causal"
    for start in range(0, len(prompts), args.batch_size):
        batch = [prompt_for_model(tokenizer, prompt, causal, args.use_chat_template) for prompt in prompts[start:start + args.batch_size]]
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=args.max_input_length)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=args.num_beams,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        if causal:
            generated = generated[:, encoded["input_ids"].shape[1]:]
        results.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return results


def load_raw_test(path: str, max_samples: Optional[int]) -> List[Dict[str, Any]]:
    samples = load_records(path)
    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]
    errors: List[str] = []
    for index, sample in enumerate(samples):
        errors.extend(validate_raw_sample(sample, index))
    if errors:
        raise ValueError("Invalid raw test data:\n" + "\n".join(errors[:30]))
    return samples


def evaluate_local(samples: Sequence[Dict[str, Any]], schema: Dict[str, Dict[str, str]], model, tokenizer, args, device) -> List[Dict[str, Any]]:
    # Phase 1: NER occurrence outputs.
    ner_prompts = [build_ner_prompt(sample["text"], schema) for sample in samples]
    ner_raw_outputs = generate_texts(model, tokenizer, ner_prompts, args, device)
    local_rows: List[Dict[str, Any]] = []
    predicted_candidates_by_row: List[List[Dict[str, Any]]] = []
    for index, (sample, raw_output) in enumerate(zip(samples, ner_raw_outputs)):
        payload = extract_json_object(raw_output)
        resolved, errors = resolve_ner_payload(sample["text"], payload)
        predicted_candidates = resolved_entities_to_candidates(sample["text"], resolved)
        predicted_candidates_by_row.append(predicted_candidates)
        local_rows.append({
            "source_id": source_id_for_sample(sample, int(sample.get("__raw_index", index))),
            "raw_index": int(sample.get("__raw_index", index)),
            "source_text": sample["text"],
            "gold_entities": sample.get("entities", []),
            "gold_relations": sample.get("relations", []),
            "ner_raw_prediction": raw_output,
            "ner_payload": payload,
            "ner_resolved_entities": resolved,
            "ner_errors": errors,
        })

    # Phase 2: Oracle RE over gold candidates.
    gold_candidates = [build_candidates(sample) for sample in samples]
    oracle_prompts = [build_re_prompt(sample["text"], candidates, schema) for sample, candidates in zip(samples, gold_candidates)]
    oracle_outputs = generate_texts(model, tokenizer, oracle_prompts, args, device)
    for row, candidates, output in zip(local_rows, gold_candidates, oracle_outputs):
        payload = extract_json_object(output)
        resolved, errors = resolve_re_payload(payload, candidates)
        row.update({
            "oracle_re_raw_prediction": output,
            "oracle_re_payload": payload,
            "oracle_re_resolved_relations": resolved,
            "oracle_re_errors": errors,
            "oracle_candidates": candidates,
        })

    # Phase 3: End-to-end RE over predicted candidates.
    non_empty_indices = [index for index, candidates in enumerate(predicted_candidates_by_row) if candidates]
    e2e_outputs_by_index: Dict[int, str] = {}
    if non_empty_indices:
        e2e_prompts = [build_re_prompt(samples[index]["text"], predicted_candidates_by_row[index], schema) for index in non_empty_indices]
        e2e_outputs = generate_texts(model, tokenizer, e2e_prompts, args, device)
        e2e_outputs_by_index.update(dict(zip(non_empty_indices, e2e_outputs)))
    for index, row in enumerate(local_rows):
        output = e2e_outputs_by_index.get(index, '{"relations":[]}')
        payload = extract_json_object(output)
        resolved, errors = resolve_re_payload(payload, predicted_candidates_by_row[index])
        row.update({
            "end_to_end_re_raw_prediction": output,
            "end_to_end_re_payload": payload,
            "end_to_end_re_resolved_relations": resolved,
            "end_to_end_re_errors": errors,
            "predicted_candidates": predicted_candidates_by_row[index],
        })
    return local_rows


def add_counts(counter: Counter, predicted: Sequence[Dict[str, Any]], gold: Sequence[Dict[str, Any]], key_fn) -> Tuple[Set[Tuple[Any, ...]], Set[Tuple[Any, ...]], Set[Tuple[Any, ...]]]:
    pred_set = {key_fn(item) for item in predicted}
    gold_set = {key_fn(item) for item in gold}
    tp, fp, fn = pred_set & gold_set, pred_set - gold_set, gold_set - pred_set
    counter["tp"] += len(tp); counter["fp"] += len(fp); counter["fn"] += len(fn)
    return tp, fp, fn


def score_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    totals = {"ner": Counter(), "oracle_re": Counter(), "end_to_end_re": Counter()}
    entity_labels: Dict[str, Counter] = defaultdict(Counter)
    oracle_labels: Dict[str, Counter] = defaultdict(Counter)
    e2e_labels: Dict[str, Counter] = defaultdict(Counter)
    errors: List[Dict[str, Any]] = []
    json_valid = Counter()
    for row in rows:
        for key in ("ner_payload", "oracle_re_payload", "end_to_end_re_payload"):
            json_valid[key] += int(row.get(key) is not None)
        ner_tp, ner_fp, ner_fn = add_counts(totals["ner"], row["ner_resolved_entities"], row["gold_entities"], entity_key)
        oracle_tp, oracle_fp, oracle_fn = add_counts(totals["oracle_re"], row["oracle_re_resolved_relations"], row["gold_relations"], relation_key)
        e2e_tp, e2e_fp, e2e_fn = add_counts(totals["end_to_end_re"], row["end_to_end_re_resolved_relations"], row["gold_relations"], relation_key)
        for name, predicted, gold, store, key_fn, label_idx in (
            ("ner", row["ner_resolved_entities"], row["gold_entities"], entity_labels, entity_key, 3),
            ("oracle", row["oracle_re_resolved_relations"], row["gold_relations"], oracle_labels, relation_key, 4),
            ("e2e", row["end_to_end_re_resolved_relations"], row["gold_relations"], e2e_labels, relation_key, 4),
        ):
            pset, gset = {key_fn(x) for x in predicted}, {key_fn(x) for x in gold}
            for label in {item[label_idx] for item in pset | gset}:
                p = {item for item in pset if item[label_idx] == label}; g = {item for item in gset if item[label_idx] == label}
                store[label]["tp"] += len(p & g); store[label]["fp"] += len(p - g); store[label]["fn"] += len(g - p)
        if ner_fp or ner_fn or oracle_fp or oracle_fn or e2e_fp or e2e_fn:
            errors.append(row)
    count = max(len(rows), 1)
    metrics = {
        "num_raw_test_samples": len(rows),
        "ner_json_valid_rate": round(json_valid["ner_payload"] / count, 6),
        "oracle_re_json_valid_rate": round(json_valid["oracle_re_payload"] / count, 6),
        "end_to_end_re_json_valid_rate": round(json_valid["end_to_end_re_payload"] / count, 6),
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
    parser = argparse.ArgumentParser(description="Evaluate Stage-2 Grounded-ID V1 with NER, Oracle RE and End-to-End RE.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model_name", default=None)
    parser.add_argument("--test_path", required=True, help="Raw gold test JSON/JSONL")
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_type", choices=["causal", "seq2seq"], default="causal")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_input_length", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--device_map", default=None)
    parser.add_argument("--trust_remote_code", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--attn_implementation", default=None)
    parser.add_argument("--use_chat_template", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--distributed_backend", choices=["nccl", "gloo"], default="nccl")
    parser.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rank, local_rank, world_size = init_distributed(args.distributed_backend)
    configure_logging(args.output_dir, args.log_level, rank)
    samples = load_raw_test(args.test_path, args.max_samples)
    schema = load_schema(args.schema_path)
    indexed_samples = [dict(sample, __raw_index=index) for index, sample in enumerate(samples)]
    local_samples = indexed_samples[rank::world_size]
    LOGGER.info("Rank evaluates %d/%d raw samples", len(local_samples), len(samples))
    model, tokenizer, device = load_model_and_tokenizer(args, local_rank, world_size)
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
            "protocol": "stage2_grounded_id_v1",
            "model_path": args.model_path,
            "test_path": args.test_path,
            "schema_path": args.schema_path,
            "world_size": world_size,
            "metrics": result["metrics"],
        }, output / "test_report.json")
        LOGGER.info("Metrics: %s", json.dumps(result["metrics"], ensure_ascii=False))
    if dist.is_initialized():
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
