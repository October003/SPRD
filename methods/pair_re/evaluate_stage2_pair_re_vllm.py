#!/usr/bin/env python3
"""Evaluate Stage-2 Pair-RE with vLLM offline batched inference.

This is the vLLM version of ``evaluate_stage2_pair_re.py``.  It keeps the same
metrics and the same experimental protocol:

1. NER is generated once for every raw text.
2. Oracle Pair-RE enumerates ALL ordered pairs among gold entity mentions.
3. End-to-End Pair-RE enumerates ALL ordered pairs among predicted entity mentions.
4. No type pruning and no gold relation-pair preselection are used.

Why this file is faster than the HF evaluator
---------------------------------------------
- NER prompts are generated in large vLLM batches.
- All Oracle pair prompts across the whole test shard are submitted in large
  chunks, rather than running sample by sample.
- All End-to-End pair prompts are also submitted in large chunks.
- LoRA adapters are supported through vLLM's ``LoRARequest``.

Typical usage
-------------
Merged/full model::

    python methods/pair_re/evaluate_stage2_pair_re_vllm.py \
      --model_path artifacts/checkpoints/pair_re/stage2_pair_re_gold_only/final \
      --test_path data/test.json \
      --schema_path schema_sprd_stage1_simple_v6.json \
      --output_dir artifacts/evals/pair_re/eval_stage2_pair_re_gold_only_vllm \
      --dtype half \
      --batch_size 128

LoRA adapter::

    python methods/pair_re/evaluate_stage2_pair_re_vllm.py \
      --model_path artifacts/checkpoints/pair_re/stage2_pair_re_gold_plus_evidence/final \
      --base_model_name Qwen/Qwen3-4B-Instruct-2507 \
      --test_path data/test.json \
      --schema_path schema_sprd_stage1_simple_v6.json \
      --output_dir artifacts/evals/pair_re/eval_stage2_pair_re_gold_plus_evidence_vllm \
      --dtype half \
      --batch_size 128 \
      --gpu_memory_utilization 0.90

Multi-GPU tensor parallel::

    CUDA_VISIBLE_DEVICES=0,1,2,3 python methods/pair_re/evaluate_stage2_pair_re_vllm.py \
      --model_path artifacts/checkpoints/pair_re/stage2_pair_re_gold_plus_evidence/final \
      --base_model_name Qwen/Qwen3-4B-Instruct-2507 \
      --test_path data/test.json \
      --schema_path schema_sprd_stage1_simple_v6.json \
      --output_dir artifacts/evals/pair_re/eval_stage2_pair_re_gold_plus_evidence_vllm_tp4 \
      --tensor_parallel_size 4 \
      --dtype half \
      --batch_size 256
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from transformers import PreTrainedTokenizerBase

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

LOGGER = logging.getLogger("evaluate_stage2_pair_re_vllm")

if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
    PreTrainedTokenizerBase.all_special_tokens_extended = property(  # type: ignore[attr-defined]
        lambda self: self.all_special_tokens
    )


# =============================================================================
# Basic utilities
# =============================================================================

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


def save_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_raw_samples(path: str, max_samples: Optional[int]) -> List[Dict[str, Any]]:
    samples = load_records(path)
    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]
    errors: List[str] = []
    for index, sample in enumerate(samples):
        errors.extend(validate_raw_sample(sample, index))
    if errors:
        raise ValueError("Invalid raw evaluation data:\n" + "\n".join(errors[:50]))
    return [dict(sample, __raw_index=index) for index, sample in enumerate(samples)]


# =============================================================================
# vLLM runner
# =============================================================================

class VLLMRunner:
    def __init__(self, args: argparse.Namespace):
        try:
            from vllm import LLM, SamplingParams  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "vLLM is not installed or is not available in this CUDA environment. "
                "Install a compatible vLLM version, or use the non-vLLM evaluator."
            ) from exc

        from vllm import LLM

        self.args = args
        self.model_path = Path(args.model_path)
        self.is_lora_adapter = (self.model_path / "adapter_config.json").exists()
        self.lora_request = None

        model_for_engine = str(self.model_path)
        tokenizer_for_engine = args.tokenizer_path or str(self.model_path)
        enable_lora = False

        if self.is_lora_adapter:
            try:
                from peft import PeftConfig
            except Exception as exc:
                raise RuntimeError(
                    "LoRA adapter evaluation requires peft to read adapter_config.json."
                ) from exc
            peft_config = PeftConfig.from_pretrained(str(self.model_path))
            base_model = args.base_model_name or peft_config.base_model_name_or_path
            if not base_model:
                raise ValueError(
                    "model_path is a LoRA adapter. Please provide --base_model_name, "
                    "or ensure adapter_config.json contains base_model_name_or_path."
                )
            model_for_engine = str(base_model)
            # Prefer adapter tokenizer if it exists; otherwise use base tokenizer.
            if args.tokenizer_path:
                tokenizer_for_engine = args.tokenizer_path
            elif (self.model_path / "tokenizer_config.json").exists():
                tokenizer_for_engine = str(self.model_path)
            else:
                tokenizer_for_engine = str(base_model)
            enable_lora = True

        llm_kwargs: Dict[str, Any] = {
            "model": model_for_engine,
            "tokenizer": tokenizer_for_engine,
            "trust_remote_code": args.trust_remote_code,
            "dtype": args.dtype,
            "max_model_len": args.max_model_len
            or (args.max_input_length + max(args.ner_max_new_tokens, args.re_max_new_tokens)),
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "tensor_parallel_size": args.tensor_parallel_size,
            "disable_log_stats": True,
            "enforce_eager": True,  # V100 doesn't support CUDA graph well
        }
        if enable_lora:
            llm_kwargs.update({
                "enable_lora": True,
                "max_lora_rank": args.max_lora_rank,
                "max_loras": args.max_loras,
            })

        LOGGER.info("Loading vLLM engine: %s", json.dumps(llm_kwargs, ensure_ascii=False, default=str))
        self.llm = LLM(**llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()

        if enable_lora:
            from vllm.lora.request import LoRARequest
            self.lora_request = LoRARequest(
                lora_name=args.lora_name,
                lora_int_id=args.lora_int_id,
                lora_local_path=str(self.model_path),
            )
            LOGGER.info("Using LoRA adapter via vLLM LoRARequest: %s", self.model_path)

    def apply_chat_template(self, prompt: str) -> str:
        if not self.args.use_chat_template:
            return prompt
        try:
            # Qwen3 chat templates may accept enable_thinking=False.  Keep a
            # fallback for tokenizers that do not support this keyword.
            if self.args.disable_thinking:
                try:
                    return self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    pass
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt

    def make_sampling_params(self, max_tokens: int):
        from vllm import SamplingParams

        kwargs: Dict[str, Any] = {
            "temperature": self.args.temperature,
            "top_p": self.args.top_p,
            "max_tokens": max_tokens,
        }
        if self.args.stop_at_eos:
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            if eos_id is not None:
                kwargs["stop_token_ids"] = [eos_id]
        return SamplingParams(**kwargs)

    def generate(self, prompts: Sequence[str], max_tokens: int, stage_name: str) -> List[str]:
        if not prompts:
            return []
        sampling_params = self.make_sampling_params(max_tokens)
        outputs: List[str] = []
        total = len(prompts)
        for start in range(0, total, self.args.batch_size):
            batch = [self.apply_chat_template(p) for p in prompts[start:start + self.args.batch_size]]
            batch_outputs = self.llm.generate(
                batch,
                sampling_params,
                lora_request=self.lora_request,
                use_tqdm=False,
            )
            outputs.extend([item.outputs[0].text.strip() if item.outputs else "" for item in batch_outputs])
            done = min(start + self.args.batch_size, total)
            if done == total or done % max(self.args.log_every, self.args.batch_size) < self.args.batch_size:
                LOGGER.info("%s progress: %d/%d (%.1f%%)", stage_name, done, total, 100.0 * done / max(total, 1))
        return outputs


# =============================================================================
# Pair job construction and decoding
# =============================================================================

PairJob = Dict[str, Any]


def build_pair_jobs(
    samples: Sequence[Dict[str, Any]],
    candidates_by_sample: Sequence[Sequence[Dict[str, Any]]],
    schema: Dict[str, Dict[str, str]],
    with_gold_label: bool,
) -> Tuple[List[str], List[PairJob]]:
    prompts: List[str] = []
    jobs: List[PairJob] = []
    for sample, candidates in zip(samples, candidates_by_sample):
        pairs = enumerate_directed_pairs(candidates)
        gold_by_pair: Dict[Tuple[str, str], Set[str]] = {}
        if with_gold_label:
            gold_by_pair = gold_labels_by_pair(sample, candidates)

        for head, tail in pairs:
            pair_key = (str(head["id"]), str(tail["id"]))
            gold_label: Optional[str] = None
            if with_gold_label:
                gold_label = single_pair_label(
                    gold_by_pair.get(pair_key, set()),
                    source_id_for_sample(sample, int(sample.get("__raw_index", 0))),
                    pair_key[0],
                    pair_key[1],
                )
            prompts.append(build_re_pair_prompt(sample["text"], head, tail, schema))
            jobs.append({
                "source_id": source_id_for_sample(sample, int(sample.get("__raw_index", 0))),
                "raw_index": int(sample.get("__raw_index", 0)),
                "head": head,
                "tail": tail,
                "gold_label": gold_label,
            })
    return prompts, jobs


def decode_pair_outputs(
    jobs: Sequence[PairJob],
    raw_outputs: Sequence[str],
    schema: Dict[str, Dict[str, str]],
    save_all_pair_predictions: bool,
) -> Dict[int, Dict[str, Any]]:
    by_raw_index: Dict[int, Dict[str, Any]] = defaultdict(lambda: {
        "relations": [],
        "pair_total": 0,
        "pair_non_null_predictions": 0,
        "pair_invalid_outputs": 0,
        "pair_json_valid": 0,
        "pair_details": [],
        "confusion": Counter(),
        "seen_relations": set(),
    })

    for job, raw_output in zip(jobs, raw_outputs):
        raw_index = int(job["raw_index"])
        group = by_raw_index[raw_index]
        group["pair_total"] += 1

        head, tail = job["head"], job["tail"]
        payload = extract_json_object(raw_output)
        resolved_relation, errors = resolve_re_pair_payload(payload, head, tail, schema)
        predicted_label = (
            str(payload.get("label"))
            if isinstance(payload, dict) and isinstance(payload.get("label"), str)
            else "__INVALID__"
        )
        if errors:
            group["pair_invalid_outputs"] += 1
            predicted_label = "__INVALID__"
        else:
            group["pair_json_valid"] += 1

        if resolved_relation is not None:
            rel_key = relation_key(resolved_relation)
            if rel_key not in group["seen_relations"]:
                group["relations"].append(resolved_relation)
                group["seen_relations"].add(rel_key)
            group["pair_non_null_predictions"] += 1

        gold_label = job.get("gold_label")
        if gold_label is not None:
            group["confusion"][(gold_label, predicted_label)] += 1

        if save_all_pair_predictions or resolved_relation is not None or errors:
            group["pair_details"].append({
                "head": {
                    "id": head["id"], "text": head["text"],
                    "label": head["label"], "occurrence": head["occurrence"],
                },
                "tail": {
                    "id": tail["id"], "text": tail["text"],
                    "label": tail["label"], "occurrence": tail["occurrence"],
                },
                "gold_label": gold_label,
                "raw_prediction": raw_output,
                "parsed_prediction": payload,
                "predicted_label": predicted_label,
                "resolved_relation": resolved_relation,
                "errors": errors,
            })

    # Convert helper-only sets/counters to serializable structures.
    finalized: Dict[int, Dict[str, Any]] = {}
    for raw_index, group in by_raw_index.items():
        finalized[raw_index] = {
            "relations": group["relations"],
            "pair_total": group["pair_total"],
            "pair_non_null_predictions": group["pair_non_null_predictions"],
            "pair_invalid_outputs": group["pair_invalid_outputs"],
            "pair_json_valid": group["pair_json_valid"],
            "pair_details": group["pair_details"],
            "confusion": group["confusion"],
        }
    return finalized


# =============================================================================
# Evaluation
# =============================================================================

def evaluate_samples(
    samples: Sequence[Dict[str, Any]],
    schema: Dict[str, Dict[str, str]],
    runner: VLLMRunner,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    # 1) NER for all raw documents.
    ner_prompts = [build_ner_prompt(sample["text"], schema) for sample in samples]
    LOGGER.info("Running NER generation for %d documents", len(ner_prompts))
    ner_outputs = runner.generate(ner_prompts, max_tokens=args.ner_max_new_tokens, stage_name="NER")

    gold_candidates_by_sample: List[List[Dict[str, Any]]] = []
    predicted_candidates_by_sample: List[List[Dict[str, Any]]] = []
    ner_payloads: List[Optional[Dict[str, Any]]] = []
    ner_resolved_entities: List[List[Dict[str, Any]]] = []
    ner_errors_list: List[List[str]] = []

    for sample, ner_raw in zip(samples, ner_outputs):
        payload = extract_json_object(ner_raw)
        entities, errors = resolve_ner_payload(sample["text"], payload)
        ner_payloads.append(payload)
        ner_resolved_entities.append(entities)
        ner_errors_list.append(errors)
        gold_candidates_by_sample.append(build_candidates(sample))
        predicted_candidates_by_sample.append(resolved_entities_to_candidates(sample["text"], entities))

    # 2) Oracle Pair-RE over ALL gold entity pairs.
    oracle_groups: Dict[int, Dict[str, Any]] = {}
    if not args.skip_oracle:
        oracle_prompts, oracle_jobs = build_pair_jobs(
            samples=samples,
            candidates_by_sample=gold_candidates_by_sample,
            schema=schema,
            with_gold_label=True,
        )
        LOGGER.info("Running Oracle Pair-RE generation for %d ordered pairs", len(oracle_prompts))
        oracle_outputs = runner.generate(
            oracle_prompts, max_tokens=args.re_max_new_tokens, stage_name="Oracle Pair-RE"
        )
        oracle_groups = decode_pair_outputs(
            oracle_jobs, oracle_outputs, schema, args.save_all_pair_predictions
        )

    # 3) End-to-End Pair-RE over ALL predicted entity pairs.
    e2e_groups: Dict[int, Dict[str, Any]] = {}
    if not args.skip_end_to_end:
        e2e_prompts, e2e_jobs = build_pair_jobs(
            samples=samples,
            candidates_by_sample=predicted_candidates_by_sample,
            schema=schema,
            with_gold_label=False,
        )
        LOGGER.info("Running End-to-End Pair-RE generation for %d ordered pairs", len(e2e_prompts))
        e2e_outputs = runner.generate(
            e2e_prompts, max_tokens=args.re_max_new_tokens, stage_name="End-to-End Pair-RE"
        )
        e2e_groups = decode_pair_outputs(
            e2e_jobs, e2e_outputs, schema, args.save_all_pair_predictions
        )

    rows: List[Dict[str, Any]] = []
    for idx, sample in enumerate(samples):
        raw_index = int(sample.get("__raw_index", idx))
        empty_pair_group = {
            "relations": [], "pair_total": 0, "pair_non_null_predictions": 0,
            "pair_invalid_outputs": 0, "pair_json_valid": 0,
            "pair_details": [], "confusion": Counter(),
        }
        oracle = oracle_groups.get(raw_index, empty_pair_group)
        e2e = e2e_groups.get(raw_index, empty_pair_group)

        rows.append({
            "source_id": source_id_for_sample(sample, raw_index),
            "raw_index": raw_index,
            "source_text": sample["text"],
            "gold_entities": sample.get("entities", []),
            "gold_relations": sample.get("relations", []),
            "ner_raw_prediction": ner_outputs[idx],
            "ner_payload": ner_payloads[idx],
            "ner_resolved_entities": ner_resolved_entities[idx],
            "ner_errors": ner_errors_list[idx],
            "oracle_candidates": gold_candidates_by_sample[idx],
            "oracle_re_resolved_relations": oracle["relations"],
            "oracle_pair_total": oracle["pair_total"],
            "oracle_pair_non_null_predictions": oracle["pair_non_null_predictions"],
            "oracle_pair_invalid_outputs": oracle["pair_invalid_outputs"],
            "oracle_pair_json_valid": oracle["pair_json_valid"],
            "oracle_pair_predictions": oracle["pair_details"],
            "oracle_confusion": {
                f"{gold} -> {pred}": count
                for (gold, pred), count in oracle["confusion"].items()
            },
            "predicted_candidates": predicted_candidates_by_sample[idx],
            "end_to_end_re_resolved_relations": e2e["relations"],
            "end_to_end_pair_total": e2e["pair_total"],
            "end_to_end_pair_non_null_predictions": e2e["pair_non_null_predictions"],
            "end_to_end_pair_invalid_outputs": e2e["pair_invalid_outputs"],
            "end_to_end_pair_json_valid": e2e["pair_json_valid"],
            "end_to_end_pair_predictions": e2e["pair_details"],
        })
    return rows


# =============================================================================
# Scoring
# =============================================================================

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
        "protocol": "stage2_pair_re_v1_vllm",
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
        "per_entity_type": {label: prf(**counter) for label, counter in sorted(entity_labels.items())},
        "per_oracle_relation_type": {label: prf(**counter) for label, counter in sorted(oracle_labels.items())},
        "per_end_to_end_relation_type": {label: prf(**counter) for label, counter in sorted(e2e_labels.items())},
        "oracle_pair_confusion_matrix": dict(sorted(oracle_confusion.items())),
    }
    return {"metrics": metrics, "predictions": list(rows), "errors": errors}


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage-2 Pair-RE using vLLM offline batched inference."
    )
    parser.add_argument("--model_path", required=True, help="Merged model path or LoRA adapter path")
    parser.add_argument("--base_model_name", default=None, help="Base model path when model_path is a LoRA adapter")
    parser.add_argument("--tokenizer_path", default=None, help="Optional tokenizer path override")
    parser.add_argument("--test_path", required=True, help="Raw gold test JSON/JSONL")
    parser.add_argument("--schema_path", required=True)
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--batch_size", type=int, default=128, help="Prompt chunk size submitted to vLLM")
    parser.add_argument("--max_input_length", type=int, default=2048)
    parser.add_argument("--max_model_len", type=int, default=None, help="Optional vLLM max_model_len override")
    parser.add_argument("--ner_max_new_tokens", type=int, default=512)
    parser.add_argument("--re_max_new_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--dtype", default="half", help="V100 usually uses half/fp16; A100 can use bfloat16")
    parser.add_argument("--trust_remote_code", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--use_chat_template", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--disable_thinking", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--stop_at_eos", type=str2bool, nargs="?", const=True, default=True)

    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--save_all_pair_predictions", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--skip_oracle", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--skip_end_to_end", type=str2bool, nargs="?", const=True, default=False)

    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_lora_rank", type=int, default=64)
    parser.add_argument("--max_loras", type=int, default=1)
    parser.add_argument("--lora_name", default="sprd_pair_re_lora")
    parser.add_argument("--lora_int_id", type=int, default=1)

    parser.add_argument("--log_every", type=int, default=2048)
    parser.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(args.output_dir, args.log_level)

    schema = load_schema(args.schema_path)
    samples = load_raw_samples(args.test_path, args.max_samples)
    LOGGER.info("Loaded %d raw samples", len(samples))

    runner = VLLMRunner(args)
    rows = evaluate_samples(samples=samples, schema=schema, runner=runner, args=args)
    rows.sort(key=lambda row: row["raw_index"])

    result = score_rows(rows)
    output = Path(args.output_dir)
    save_json(result["metrics"], output / "test_metrics.json")
    save_json(result["predictions"], output / "test_predictions.json")
    save_json(result["errors"], output / "test_errors.json")
    save_json({
        "protocol": "stage2_pair_re_v1_vllm",
        "model_path": args.model_path,
        "base_model_name": args.base_model_name,
        "test_path": args.test_path,
        "schema_path": args.schema_path,
        "backend": "vllm",
        "tensor_parallel_size": args.tensor_parallel_size,
        "batch_size": args.batch_size,
        "candidate_pruning": "none",
        "full_pair_evaluation": True,
        "metrics": result["metrics"],
    }, output / "test_report.json")
    LOGGER.info("Metrics: %s", json.dumps(result["metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
