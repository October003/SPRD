#!/usr/bin/env python3
"""Stage-2 Full-Pair RE multi-task training for one shared generative Student.

The model is still ONE shared CausalLM/Seq2SeqLM with one optional LoRA adapter.
It learns:
- ner_predict: entity mention prediction via text/label/occurrence;
- re_pair_predict_oracle: one ordered GOLD entity pair -> relation/NO_RELATION;
- ner_evidence and re_pair_evidence_oracle: optional verified evidence auxiliary tasks.

Validation reads raw val JSON and enumerates ALL ordered gold-entity pairs.
Thus Oracle Pair-RE still measures relation discovery rather than only
classification on already-known positive pairs.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments,
    set_seed,
)

from data_loader_stage2_pair_re import FORMAT_VERSION, load_dataset_with_reports

try:
    from peft import LoraConfig, TaskType, get_peft_model
except ImportError:
    LoraConfig = None
    TaskType = None
    get_peft_model = None


LOGGER = logging.getLogger("stage2_pair_re_v1")

if os.environ.get("DISABLE_CUDNN", "").strip().lower() in {"1", "true", "yes", "on"}:
    torch.backends.cudnn.enabled = False


# =============================================================================
# CLI / general utilities
# =============================================================================

def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got {value!r}")


def filter_supported_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Handle transformers versions using eval_strategy/evaluation_strategy."""
    parameters = set(inspect.signature(cls.__init__).parameters)
    kwargs = dict(kwargs)
    if "eval_strategy" in kwargs and "eval_strategy" not in parameters:
        if "evaluation_strategy" in parameters:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return {key: value for key, value in kwargs.items() if key in parameters and value is not None}


def set_local_cuda_device() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if torch.cuda.is_available() and local_rank >= 0:
        torch.cuda.set_device(local_rank)


def is_primary_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def configure_logging(output_dir: str, level: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if is_primary_process():
        handlers.append(logging.FileHandler(Path(output_dir) / "train.log", encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def resolve_dtype(args: argparse.Namespace) -> Optional[torch.dtype]:
    if args.bf16 and torch.cuda.is_available():
        return torch.bfloat16
    if args.fp16 and torch.cuda.is_available():
        return torch.float16
    return None


class LossLogCallback(transformers.TrainerCallback):
    """Persist step-level loss/eval logging as JSONL for experiment auditing."""

    def __init__(self, output_dir: str):
        self.path = Path(output_dir) / "loss.jsonl"

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_local_process_zero or not logs:
            return
        payload: Dict[str, Any] = {"step": int(state.global_step)}
        for key, value in logs.items():
            if hasattr(value, "item"):
                value = value.item()
            try:
                payload[key] = float(value)
            except (TypeError, ValueError):
                payload[key] = value
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


# =============================================================================
# Stage 2 task weighting and preprocessing
# =============================================================================

def task_weight(example: Dict[str, Any], args: argparse.Namespace) -> float:
    """Calculate one example's contribution to the shared multi-task loss."""
    base = float(example.get("loss_weight", 1.0))
    task_type = str(example.get("task_type", ""))
    supervision = str(example.get("supervision_type", "predict"))
    family = str(example.get("task_family", "ner"))
    supervision_weight = (
        args.predict_loss_weight if supervision == "predict" else args.evidence_loss_weight
    )
    family_weight = args.ner_loss_weight if family == "ner" else args.re_loss_weight
    task_specific_weight = args.re_set_predict_loss_weight if task_type == "re_set_predict" else 1.0
    return base * supervision_weight * family_weight * task_specific_weight


def format_prompt_for_causal(tokenizer, prompt: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return prompt
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return prompt


def append_eos(ids: List[int], tokenizer) -> List[int]:
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not ids or ids[-1] != eos_id):
        return ids + [eos_id]
    return ids


def build_preprocess_function(
    tokenizer,
    args: argparse.Namespace,
    use_chat_template: bool,
):
    """Return a batched tokenizer for the four latest multi-task records."""

    def preprocess(batch: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        prompts = [str(value or "") for value in batch["model_input"]]
        targets = [str(value or "") for value in batch["target_text"]]
        weights = [
            task_weight(
                {
                    "loss_weight": loss_weight,
                    "task_type": task_type,
                    "supervision_type": supervision,
                    "task_family": family,
                },
                args,
            )
            for loss_weight, task_type, supervision, family in zip(
                batch["loss_weight"],
                batch["task_type"],
                batch["supervision_type"],
                batch["task_family"],
            )
        ]

        if args.model_type == "seq2seq":
            encoded_inputs = tokenizer(
                prompts,
                max_length=args.max_input_length,
                truncation=True,
                padding=False,
            )
            encoded_targets = tokenizer(
                text_target=targets,
                max_length=args.max_output_length,
                truncation=True,
                padding=False,
            )
            encoded_inputs["labels"] = encoded_targets["input_ids"]
            encoded_inputs["sample_weight"] = weights
            return encoded_inputs

        formatted_prompts = [
            format_prompt_for_causal(tokenizer, prompt, use_chat_template)
            for prompt in prompts
        ]
        prompt_encoding = tokenizer(
            formatted_prompts,
            max_length=args.max_input_length,
            truncation=True,
            padding=False,
            add_special_tokens=False,
        )
        target_encoding = tokenizer(
            targets,
            max_length=args.max_output_length,
            truncation=True,
            padding=False,
            add_special_tokens=False,
        )

        input_ids: List[List[int]] = []
        attention_masks: List[List[int]] = []
        labels: List[List[int]] = []
        generation_ids: List[List[int]] = []
        generation_masks: List[List[int]] = []
        for prompt_ids, target_ids in zip(
            prompt_encoding["input_ids"], target_encoding["input_ids"]
        ):
            answer_ids = append_eos(list(target_ids), tokenizer)
            combined = list(prompt_ids) + answer_ids
            input_ids.append(combined)
            attention_masks.append([1] * len(combined))
            labels.append([-100] * len(prompt_ids) + answer_ids)
            generation_ids.append(list(prompt_ids))
            generation_masks.append([1] * len(prompt_ids))

        return {
            "input_ids": input_ids,
            "attention_mask": attention_masks,
            "labels": labels,
            "gen_input_ids": generation_ids,
            "gen_attention_mask": generation_masks,
            "sample_weight": weights,
        }

    return preprocess


# =============================================================================
# Data collators
# =============================================================================

def pad_sequences(
    sequences: Sequence[Sequence[int]],
    pad_value: int,
    padding_side: str = "right",
) -> torch.Tensor:
    maximum = max((len(sequence) for sequence in sequences), default=0)
    padded: List[List[int]] = []
    for sequence in sequences:
        values = list(sequence)
        padding = [pad_value] * (maximum - len(values))
        padded.append(padding + values if padding_side == "left" else values + padding)
    return torch.tensor(padded, dtype=torch.long)


class WeightedSeq2SeqCollator:
    """Wrap the HF seq2seq collator and retain per-example multi-task weights."""

    def __init__(self, tokenizer, model):
        self.base = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        weights = [float(feature.pop("sample_weight")) for feature in features]
        batch = self.base(features)
        batch["sample_weight"] = torch.tensor(weights, dtype=torch.float)
        return batch


class WeightedCausalCollator:
    """Pad causal train sequences and prompt-only generation sequences."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            raise ValueError("Causal tokenizer needs pad_token_id")

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        weights = torch.tensor([float(feature["sample_weight"]) for feature in features], dtype=torch.float)
        padding_side = self.tokenizer.padding_side
        return {
            "input_ids": pad_sequences(
                [feature["input_ids"] for feature in features], self.pad_id, padding_side
            ),
            "attention_mask": pad_sequences(
                [feature["attention_mask"] for feature in features], 0, padding_side
            ),
            "labels": pad_sequences(
                [feature["labels"] for feature in features], -100, padding_side
            ),
            "gen_input_ids": pad_sequences(
                [feature["gen_input_ids"] for feature in features], self.pad_id, padding_side
            ),
            "gen_attention_mask": pad_sequences(
                [feature["gen_attention_mask"] for feature in features], 0, padding_side
            ),
            "sample_weight": weights,
        }


# =============================================================================
# Weighted multi-task loss trainers
# =============================================================================

class WeightedLossMixin:
    """Sample-balanced weighted token loss shared by prediction/evidence tasks."""

    is_causal_model: bool = False

    def _weighted_loss(
        self,
        model,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False,
    ):
        inputs = dict(inputs)
        weights = inputs.pop("sample_weight", None)
        inputs.pop("gen_input_ids", None)
        inputs.pop("gen_attention_mask", None)
        labels = inputs.get("labels")

        outputs = model(**inputs)
        logits = outputs.logits
        if labels is None:
            loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

        if self.is_causal_model:
            logits = logits[:, :-1, :].contiguous()
            labels = labels[:, 1:].contiguous()

        token_losses = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(labels.size(0), -1)
        valid_tokens = labels.ne(-100)
        per_example = token_losses.sum(dim=1) / valid_tokens.sum(dim=1).clamp_min(1)

        if weights is None:
            loss = per_example.mean()
        else:
            weights = weights.to(per_example.device, dtype=per_example.dtype)
            loss = (per_example * weights).sum() / weights.sum().clamp_min(1e-8)

        return (loss, outputs) if return_outputs else loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        return self._weighted_loss(model, inputs, return_outputs=return_outputs)


class Stage2Seq2SeqTrainer(WeightedLossMixin, Seq2SeqTrainer):
    is_causal_model = False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **gen_kwargs):
        inputs = dict(inputs)
        inputs.pop("sample_weight", None)
        return super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )


class Stage2CausalTrainer(WeightedLossMixin, Trainer):
    is_causal_model = True

    def __init__(self, *args, generation_max_new_tokens: int = 1024, generation_num_beams: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.generation_max_new_tokens = generation_max_new_tokens
        self.generation_num_beams = generation_num_beams

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        prepared = self._prepare_inputs(dict(inputs))
        labels = prepared.get("labels")
        with torch.no_grad():
            loss = self.compute_loss(model, prepared).detach()

        if prediction_loss_only:
            return loss, None, None

        generation_ids = prepared["gen_input_ids"]
        generation_mask = prepared["gen_attention_mask"]
        token_processor = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
        if token_processor is None:
            raise RuntimeError("Trainer has no tokenizer/processing_class for generation")
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float32):
            generated = model.generate(
                input_ids=generation_ids,
                attention_mask=generation_mask,
                max_new_tokens=self.generation_max_new_tokens,
                num_beams=self.generation_num_beams,
                do_sample=False,
                pad_token_id=token_processor.pad_token_id,
                eos_token_id=token_processor.eos_token_id,
            )
        # Decoder-only generation returns prompt + completion. Retain completion only.
        completions = generated[:, generation_ids.shape[1]:]
        return loss, completions, labels


# =============================================================================
# Validation metrics for occurrence NER and Full Oracle Pair-RE
# =============================================================================

def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    cleaned = str(text or "").replace("```json", "").replace("```", "").strip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def entity_tuple(entity: Dict[str, Any]) -> Tuple[Any, ...]:
    try:
        return (str(entity["text"]), str(entity["label"]), int(entity["occurrence"]))
    except (KeyError, TypeError, ValueError):
        return ("<MALFORMED>", repr(entity))


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def build_compute_metrics(tokenizer, task_types: Sequence[str]):
    """Compute NER F1 and Oracle Pair-RE relation F1 on all validation pairs.

    For one Pair-RE validation row:
    - positive gold + correct positive prediction -> TP;
    - positive gold + NO_RELATION/invalid prediction -> FN;
    - positive gold + wrong positive label -> one FN and one FP;
    - NO_RELATION gold + positive prediction -> FP;
    - correct NO_RELATION -> no relation-count contribution.
    """
    def compute_metrics(eval_prediction) -> Dict[str, float]:
        predictions, label_ids = eval_prediction
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        label_ids = np.where(label_ids == -100, tokenizer.pad_token_id, label_ids)
        pred_texts = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        gold_texts = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        ner = Counter(tp=0, fp=0, fn=0)
        relation = Counter(tp=0, fp=0, fn=0)
        pair_total = 0
        pair_correct = 0
        pair_positive_gold = 0
        pair_non_null_predictions = 0
        valid_json = 0

        for task_type, predicted_text, gold_text in zip(task_types, pred_texts, gold_texts):
            pred = extract_json_object(predicted_text)
            gold = extract_json_object(gold_text)
            if gold is None:
                continue
            valid_json += int(pred is not None)
            pred = pred or {}

            if task_type == "ner_predict":
                predicted_items = {
                    entity_tuple(item)
                    for item in pred.get("entities", [])
                    if isinstance(item, dict)
                }
                gold_items = {
                    entity_tuple(item)
                    for item in gold.get("entities", [])
                    if isinstance(item, dict)
                }
                ner["tp"] += len(predicted_items & gold_items)
                ner["fp"] += len(predicted_items - gold_items)
                ner["fn"] += len(gold_items - predicted_items)
                continue

            if task_type != "re_pair_predict_oracle":
                continue

            pair_total += 1
            gold_label = gold.get("label") if isinstance(gold.get("label"), str) else "NO_RELATION"
            pred_label = pred.get("label") if isinstance(pred.get("label"), str) else "__INVALID__"
            pair_correct += int(pred_label == gold_label)
            pair_positive_gold += int(gold_label != "NO_RELATION")
            pair_non_null_predictions += int(pred_label not in {"NO_RELATION", "__INVALID__"})

            if gold_label != "NO_RELATION":
                if pred_label == gold_label:
                    relation["tp"] += 1
                else:
                    relation["fn"] += 1
                    if pred_label not in {"NO_RELATION", "__INVALID__"}:
                        relation["fp"] += 1
            elif pred_label not in {"NO_RELATION", "__INVALID__"}:
                relation["fp"] += 1

        ner_metrics = prf(ner["tp"], ner["fp"], ner["fn"])
        relation_metrics = prf(relation["tp"], relation["fp"], relation["fn"])
        return {
            "entity_precision": ner_metrics["precision"],
            "entity_recall": ner_metrics["recall"],
            "entity_f1": ner_metrics["f1"],
            "oracle_relation_precision": relation_metrics["precision"],
            "oracle_relation_recall": relation_metrics["recall"],
            "oracle_relation_f1": relation_metrics["f1"],
            "pair_accuracy": pair_correct / max(pair_total, 1),
            "pair_positive_gold_count": float(pair_positive_gold),
            "pair_non_null_prediction_count": float(pair_non_null_predictions),
            "avg_f1": (ner_metrics["f1"] + relation_metrics["f1"]) / 2,
            "json_valid_rate": valid_json / max(len(gold_texts), 1),
        }
    return compute_metrics


# =============================================================================
# Model / training setup
# =============================================================================

def build_model_and_tokenizer(args: argparse.Namespace):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=False,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither pad_token nor eos_token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" if args.model_type == "causal" else "right"

    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    dtype = resolve_dtype(args)
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation

    model_cls = AutoModelForCausalLM if args.model_type == "causal" else AutoModelForSeq2SeqLM
    model = model_cls.from_pretrained(args.model_name, **load_kwargs)

    if args.use_lora:
        if get_peft_model is None:
            raise ImportError("PEFT is required when --use_lora true: pip install peft")
        targets = [name.strip() for name in args.lora_target_modules.split(",") if name.strip()]
        peft_task = TaskType.CAUSAL_LM if args.model_type == "causal" else TaskType.SEQ_2_SEQ_LM
        lora_cfg = LoraConfig(
            task_type=peft_task,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        if args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if is_primary_process():
            model.print_trainable_parameters()

    if args.gradient_checkpointing and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model, tokenizer


def limit_split(dataset, limit: Optional[int], seed: int):
    if limit is None or len(dataset) <= limit:
        return dataset
    shuffled = dataset.shuffle(seed=seed)
    return shuffled.select(range(limit))


def build_training_arguments(args: argparse.Namespace, has_eval: bool):
    eval_strategy = args.eval_strategy if has_eval else "no"
    common = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy=eval_strategy,
        eval_steps=args.eval_steps if eval_strategy == "steps" else None,
        load_best_model_at_end=has_eval and eval_strategy != "no" and args.save_strategy == eval_strategy,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=args.fp16 and torch.cuda.is_available(),
        bf16=args.bf16 and torch.cuda.is_available(),
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False,
        report_to=args.report_to,
        seed=args.seed,
        data_seed=args.seed,
        deepspeed=args.deepspeed,
    )
    if args.model_type == "seq2seq":
        common.update(
            predict_with_generate=has_eval,
            generation_max_length=args.max_output_length,
            generation_num_beams=args.generation_num_beams,
        )
        return Seq2SeqTrainingArguments(
            **filter_supported_kwargs(Seq2SeqTrainingArguments, common)
        )
    return TrainingArguments(**filter_supported_kwargs(TrainingArguments, common))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage-2 Pair-RE multi-task SFT: one shared Student, occurrence NER and ordered-pair relation decisions."
    )
    # Latest data only.
    parser.add_argument("--config", default=None, help="Optional YAML experiment configuration; explicit CLI arguments override YAML values")
    parser.add_argument("--train_path", default=None, help="Stage-2 Pair-RE train .jsonl from build_stage2_pair_re_data.py")
    parser.add_argument("--val_path", default=None, help="Raw gold validation .json/.jsonl with text/entities/relations")
    parser.add_argument("--schema_path", default=None, help="Schema JSON used to construct validation prompts")
    parser.add_argument("--training_mode", choices=["gold_only", "gold_plus_evidence", "evidence_only"], default="gold_plus_evidence")
    parser.add_argument("--expected_version", default=FORMAT_VERSION)

    # Model.
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--model_type", choices=["causal", "seq2seq"], default="causal")
    parser.add_argument("--output_dir", default="artifacts/checkpoints/pair_re/stage2_pair_re_v1")
    parser.add_argument("--trust_remote_code", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--attn_implementation", default=None)
    parser.add_argument("--use_chat_template", type=str2bool, nargs="?", const=True, default=True)

    # Latest multi-task loss weights.
    parser.add_argument("--predict_loss_weight", type=float, default=1.0)
    parser.add_argument("--evidence_loss_weight", type=float, default=1.0)
    parser.add_argument("--ner_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_set_predict_loss_weight", type=float, default=1.0, help="Extra loss multiplier only for text-level re_set_predict records.")
    parser.add_argument("--re_positive_loss_weight", type=float, default=1.0, help="Training multiplier for positive relation pair prediction records.")
    parser.add_argument("--re_negative_loss_weight", type=float, default=0.5, help="Training multiplier for NO_RELATION pair prediction records.")

    # Tokenization / generation.
    parser.add_argument("--max_input_length", type=int, default=1024)
    parser.add_argument("--max_output_length", type=int, default=1024)
    parser.add_argument("--generation_max_new_tokens", type=int, default=1024)
    parser.add_argument("--generation_num_beams", type=int, default=1)

    # Optimisation.
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_epochs", type=float, default=3.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)

    # Runtime.
    parser.add_argument("--fp16", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--bf16", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--gradient_checkpointing", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--deepspeed", default=None)
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")

    # Checkpoint / evaluation.
    parser.add_argument("--eval_strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--resume_from_checkpoint", default=None)

    # LoRA.
    parser.add_argument("--use_lora", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--merge_lora_after_train", type=str2bool, nargs="?", const=True, default=False)
    return parser



def load_yaml_config(path: str) -> Dict[str, Any]:
    """Load a flat YAML experiment file for reproducible Stage-2 runs."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "YAML configuration requires PyYAML. Install it with: pip install pyyaml"
        ) from exc
    with open(path, "r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream) or {}
    if not isinstance(payload, dict):
        raise ValueError("Configuration YAML must contain top-level key/value pairs.")
    valid_keys = {action.dest for action in build_parser()._actions if action.dest != "help"}
    unknown = set(payload) - valid_keys
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    return payload


def parse_args() -> argparse.Namespace:
    """Read optional YAML defaults, then let CLI arguments override them."""
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    preliminary, _ = pre_parser.parse_known_args()

    parser = build_parser()
    if preliminary.config:
        parser.set_defaults(**load_yaml_config(preliminary.config))
    args = parser.parse_args()
    if not args.train_path:
        parser.error("--train_path must be supplied either in YAML config or on the command line.")
    if not args.model_name:
        parser.error("--model_name must be supplied either in YAML config or on the command line.")
    if not args.schema_path:
        parser.error("--schema_path must be supplied either in YAML config or on the command line.")
    return args


def main() -> None:
    args = parse_args()
    if args.fp16 and args.bf16:
        raise ValueError("--fp16 and --bf16 cannot both be true")
    if args.evidence_loss_weight < 0 or args.predict_loss_weight < 0:
        raise ValueError("Loss weights must be non-negative")

    set_local_cuda_device()
    configure_logging(args.output_dir, args.log_level)
    set_seed(args.seed)
    LOGGER.info("Stage 2 protocol: Full-Pair RE V1; one shared Student model with multi-task evidence supervision")
    LOGGER.info("Arguments: %s", vars(args))

    dataset, reports = load_dataset_with_reports(
        train_path=args.train_path,
        schema_path=args.schema_path,
        val_path=args.val_path,
        training_mode=args.training_mode,
        re_positive_loss_weight=args.re_positive_loss_weight,
        re_negative_loss_weight=args.re_negative_loss_weight,
    )
    for split_name, report in reports.items():
        LOGGER.info("Dataset report [%s]: %s", split_name, json.dumps(report, ensure_ascii=False))

    dataset["train"] = limit_split(dataset["train"], args.max_train_samples, args.seed)
    if "val" in dataset:
        dataset["val"] = limit_split(dataset["val"], args.max_eval_samples, args.seed)
    if "test" in dataset:
        dataset["test"] = limit_split(dataset["test"], args.max_test_samples, args.seed)

    model, tokenizer = build_model_and_tokenizer(args)

    # Only Grounded-ID V1 tasks are retained; offsets are never generated by the student model.
    use_chat_template = bool(args.use_chat_template and args.model_type == "causal")
    preprocess = build_preprocess_function(tokenizer, args, use_chat_template)
    tokenized = {}
    for split_name, split in dataset.items():
        tokenized[split_name] = split.map(
            preprocess,
            batched=True,
            remove_columns=split.column_names,
            desc=f"Tokenizing {split_name}",
        )

    has_eval = "val" in tokenized and len(tokenized["val"]) > 0
    training_args = build_training_arguments(args, has_eval=has_eval)

    if args.model_type == "seq2seq":
        collator = WeightedSeq2SeqCollator(tokenizer, model)
        trainer_cls = Stage2Seq2SeqTrainer
        trainer_extra: Dict[str, Any] = {}
    else:
        collator = WeightedCausalCollator(tokenizer)
        trainer_cls = Stage2CausalTrainer
        trainer_extra = {
            "generation_max_new_tokens": args.generation_max_new_tokens,
            "generation_num_beams": args.generation_num_beams,
        }

    compute_metrics = None
    if has_eval and args.model_type == "seq2seq":
        eval_task_types = list(dataset["val"]["task_type"])
        compute_metrics = build_compute_metrics(tokenizer, eval_task_types)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized["train"],
        "eval_dataset": tokenized.get("val"),
        "data_collator": collator,
        "compute_metrics": compute_metrics,
        **trainer_extra,
    }
    # Newer transformers calls this processing_class; older releases use tokenizer.
    base_trainer = Seq2SeqTrainer if args.model_type == "seq2seq" else Trainer
    if "processing_class" in inspect.signature(base_trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = trainer_cls(**trainer_kwargs)
    trainer.add_callback(LossLogCallback(args.output_dir))

    LOGGER.info(
        "Starting training: train=%d val=%s mode=%s predict_weight=%.3f evidence_weight=%.3f",
        len(tokenized["train"]),
        len(tokenized["val"]) if has_eval else "none",
        args.training_mode,
        args.predict_loss_weight,
        args.evidence_loss_weight,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    final_path = Path(args.output_dir) / "final"
    if is_primary_process():
        final_path.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Saving final model to %s", final_path)
        if args.use_lora and args.merge_lora_after_train and hasattr(trainer.model, "merge_and_unload"):
            merged = trainer.model.merge_and_unload()
            merged.save_pretrained(final_path, safe_serialization=True)
        else:
            trainer.save_model(str(final_path))
        tokenizer.save_pretrained(final_path)
        with (Path(args.output_dir) / "dataset_reports.json").open("w", encoding="utf-8") as stream:
            json.dump(reports, stream, ensure_ascii=False, indent=2)

    LOGGER.info("Training complete. Use evaluate_stage2_pair_re.py for Full-Pair Oracle and End-to-End test evaluation.")


if __name__ == "__main__":
    main()
