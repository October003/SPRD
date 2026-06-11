#!/usr/bin/env python3
"""Evaluate one shared Stage-2 Pair-RE Student on raw gold test data.

Metrics
-------
1. Entity mention F1: NER predicts text/label/occurrence; offsets restored in code.
2. Oracle Pair-RE F1: enumerate ALL ordered pairs among GOLD entity mentions.
3. End-to-End Pair-RE F1: enumerate ALL ordered pairs among PREDICTED entities.

No type pruning or gold-relation-pair preselection is applied in the main
evaluation.  The same generative Student model executes both the NER task and
the pair-relation-decision task.

Multi-GPU
---------
Run with torchrun. Each rank evaluates a disjoint shard of raw documents and
rank 0 gathers rows and computes final metrics.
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

try:
    from peft import PeftConfig, PeftModel
except ImportError:
    PeftConfig = None
    PeftModel = None

LOGGER = logging.getLogger("evaluate_stage2_pair_re")


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(value)


def distributed_environment() -> Tuple[int, int, int]:
    return (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("LOCAL_RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )


def init_distributed(backend: str) -> Tuple[int, int, int]:
    rank, local_rank, world_size = distributed_environment()
    if world_size > 1:
        if not torch.cuda.is_available():
            raise RuntimeError("torchrun data-parallel evaluation requires CUDA GPUs.")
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
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(output_dir) / filename, encoding="utf-8"),
        ],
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
    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    dtype = resolve_dtype(args.dtype)
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation
    if args.device_map:
        if world_size > 1:
            raise ValueError("Do not use --device_map with torchrun data parallel evaluation.")
        load_kwargs["device_map"] = args.device_map

    if adapter:
        if PeftConfig is None or PeftModel is None:
            raise ImportError("Evaluating a LoRA adapter requires peft: pip install peft")
        peft_config = PeftConfig.from_pretrained(args.model_path)
        base_path = args.base_model_name or peft_config.base_model_name_or_path
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_path, use_fast=False, trust_remote_code=args.trust_remote_code
            )
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(
                base_path, use_fast=False, trust_remote_code=args.trust_remote_code
            )
        base_model = model_cls.from_pretrained(base_path, **load_kwargs)
        model = PeftModel.from_pretrained(base_model, args.model_path)
        LOGGER.info("Loaded adapter %s over %s", args.model_path, base_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path, use_fast=False, trust_remote_code=args.trust_remote_code
        )
        model = model_cls.from_pretrained(args.model_path, **load_kwargs)
        LOGGER.info("Loaded full/merged model %s", args.model_path)

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer requires pad_token or eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" if args.model_type == "causal" else "right"

    if not args.device_map:
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        model.to(device)
    else:
        device = next(model.parameters()).device
    model.eval()
    return model, tokenizer, device


def prompt_for_model(tokenizer, prompt: str, args: argparse.Namespace) -> str:
    if args.model_type != "causal" or not args.use_chat_template:
        return prompt
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return prompt


def generate_texts(
    model,
    tokenizer,
    prompts: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
    max_new_tokens: int,
) -> List[str]:
    if not prompts:
        return []
    outputs: List[str] = []
    for start in range(0, len(prompts), args.batch_size):
        raw_batch = prompts[start:start + args.batch_size]
        batch = [prompt_for_model(tokenizer, prompt, args) for prompt in raw_batch]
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
        if args.model_type == "causal":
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


def classify_all_pairs(
    text: str,
    candidates: Sequence[Dict[str, Any]],
    schema: Dict[str, Dict[str, str]],
    model,
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
    gold_sample: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    pairs = enumerate_directed_pairs(candidates)
    prompts = [build_re_pair_prompt(text, head, tail, schema) for head, tail in pairs]
    raw_outputs = generate_texts(
        model, tokenizer, prompts, args, device, max_new_tokens=args.re_max_new_tokens
    )

    gold_by_pair: Dict[Tuple[str, str], Set[str]] = {}
    if gold_sample is not None:
        gold_by_pair = gold_labels_by_pair(gold_sample, candidates)

    predicted_relations: List[Dict[str, Any]] = []
    pair_details: List[Dict[str, Any]] = []
    invalid_count = 0
    non_null_count = 0
    seen_relations: Set[Tuple[Any, ...]] = set()
    confusion = Counter()

    for (head, tail), raw_output in zip(pairs, raw_outputs):
        payload = extract_json_object(raw_output)
        resolved_relation, errors = resolve_re_pair_payload(payload, head, tail, schema)
        predicted_label = (
            str(payload.get("label"))
            if isinstance(payload, dict) and isinstance(payload.get("label"), str)
            else "__INVALID__"
        )
        if errors:
            invalid_count += 1
            predicted_label = "__INVALID__"
        if resolved_relation is not None:
            key = relation_key(resolved_relation)
            if key not in seen_relations:
                predicted_relations.append(resolved_relation)
                seen_relations.add(key)
            non_null_count += 1

        gold_label = None
        if gold_sample is not None:
            pair_key = (str(head["id"]), str(tail["id"]))
            gold_label = single_pair_label(
                gold_by_pair.get(pair_key, set()),
                source_id_for_sample(gold_sample, int(gold_sample.get("__raw_index", 0))),
                pair_key[0],
                pair_key[1],
            )
            confusion[(gold_label, predicted_label)] += 1

        if args.save_all_pair_predictions or resolved_relation is not None or errors:
            pair_details.append({
                "head": {"id": head["id"], "text": head["text"], "label": head["label"], "occurrence": head["occurrence"]},
                "tail": {"id": tail["id"], "text": tail["text"], "label": tail["label"], "occurrence": tail["occurrence"]},
                "gold_label": gold_label,
                "raw_prediction": raw_output,
                "parsed_prediction": payload,
                "predicted_label": predicted_label,
                "resolved_relation": resolved_relation,
                "errors": errors,
            })

    return {
        "relations": predicted_relations,
        "pair_total": len(pairs),
        "pair_non_null_predictions": non_null_count,
        "pair_invalid_outputs": invalid_count,
        "pair_json_valid": len(pairs) - invalid_count,
        "pair_details": pair_details,
        "confusion": confusion,
    }


def evaluate_local(
    samples: Sequence[Dict[str, Any]],
    schema: Dict[str, Dict[str, str]],
    model,
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> List[Dict[str, Any]]:
    ner_prompts = [build_ner_prompt(sample["text"], schema) for sample in samples]
    ner_outputs = generate_texts(
        model, tokenizer, ner_prompts, args, device, max_new_tokens=args.ner_max_new_tokens
    )
    rows: List[Dict[str, Any]] = []

    for sample, ner_raw in zip(samples, ner_outputs):
        ner_payload = extract_json_object(ner_raw)
        ner_entities, ner_errors = resolve_ner_payload(sample["text"], ner_payload)
        predicted_candidates = resolved_entities_to_candidates(sample["text"], ner_entities)
        gold_candidates = build_candidates(sample)

        oracle = classify_all_pairs(
            text=sample["text"],
            candidates=gold_candidates,
            schema=schema,
            model=model,
            tokenizer=tokenizer,
            args=args,
            device=device,
            gold_sample=sample,
        )
        end_to_end = classify_all_pairs(
            text=sample["text"],
            candidates=predicted_candidates,
            schema=schema,
            model=model,
            tokenizer=tokenizer,
            args=args,
            device=device,
            gold_sample=None,
        )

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
            "oracle_re_resolved_relations": oracle["relations"],
            "oracle_pair_total": oracle["pair_total"],
            "oracle_pair_non_null_predictions": oracle["pair_non_null_predictions"],
            "oracle_pair_invalid_outputs": oracle["pair_invalid_outputs"],
            "oracle_pair_json_valid": oracle["pair_json_valid"],
            "oracle_pair_predictions": oracle["pair_details"],
            "oracle_confusion": {f"{gold} -> {pred}": count for (gold, pred), count in oracle["confusion"].items()},
            "predicted_candidates": predicted_candidates,
            "end_to_end_re_resolved_relations": end_to_end["relations"],
            "end_to_end_pair_total": end_to_end["pair_total"],
            "end_to_end_pair_non_null_predictions": end_to_end["pair_non_null_predictions"],
            "end_to_end_pair_invalid_outputs": end_to_end["pair_invalid_outputs"],
            "end_to_end_pair_json_valid": end_to_end["pair_json_valid"],
            "end_to_end_pair_predictions": end_to_end["pair_details"],
        })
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
        "protocol": "stage2_pair_re_v1",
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
        description="Evaluate one shared Stage-2 Student with Full-Pair Oracle and End-to-End RE."
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model_name", default=None)
    parser.add_argument("--test_path", required=True, help="Raw gold test JSON/JSONL")
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_type", choices=["causal", "seq2seq"], default="causal")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_input_length", type=int, default=2048)
    parser.add_argument("--ner_max_new_tokens", type=int, default=512)
    parser.add_argument("--re_max_new_tokens", type=int, default=32)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--device_map", default=None)
    parser.add_argument("--trust_remote_code", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--attn_implementation", default=None)
    parser.add_argument("--use_chat_template", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--save_all_pair_predictions", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--distributed_backend", choices=["nccl", "gloo"], default="nccl")
    parser.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rank, local_rank, world_size = init_distributed(args.distributed_backend)
    configure_logging(args.output_dir, args.log_level, rank)
    schema = load_schema(args.schema_path)
    samples = load_raw_samples(args.test_path, args.max_samples)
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
            "protocol": "stage2_pair_re_v1",
            "model_path": args.model_path,
            "test_path": args.test_path,
            "schema_path": args.schema_path,
            "world_size": world_size,
            "full_pair_evaluation": True,
            "candidate_pruning": "none",
            "metrics": result["metrics"],
        }, output / "test_report.json")
        LOGGER.info("Metrics: %s", json.dumps(result["metrics"], ensure_ascii=False))

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
