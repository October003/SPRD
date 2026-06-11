#!/usr/bin/env python3
"""Stage-2 Pair-RE SFT with TKRE-style relation-anchor span contrast.

This is a small-model experiment path, not a replacement for the main Pair-RE
trainer.  It keeps the ordinary generative SFT objective and adds an auxiliary
span-level contrastive loss built from accepted positive RE evidence records:

    anchor: relation label + relation description
    positive: verified trigger/evidence span
    negative: non-evidence span sampled from the same source text

The loss pulls the final hidden-state representation of the relation anchor
toward the positive span and away from the negative span.
"""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

PAIR_RE_DIR = Path(__file__).resolve().parents[1] / "pair_re"
if str(PAIR_RE_DIR) not in sys.path:
    sys.path.insert(0, str(PAIR_RE_DIR))

from data_loader_stage2_pair_re import load_train_examples, raw_prediction_records  # noqa: E402

try:
    import yaml
except ImportError:
    yaml = None

try:
    from peft import LoraConfig, TaskType, get_peft_model
except ImportError:
    LoraConfig = None
    TaskType = None
    get_peft_model = None

LOGGER = logging.getLogger("train_stage2_pair_re_span_scl")
NO_RELATION = "NO_RELATION"
MARKERS = {
    "anchor_start": "<ANCHOR>",
    "anchor_end": "</ANCHOR>",
    "pos_start": "<POS_SPAN>",
    "pos_end": "</POS_SPAN>",
    "neg_start": "<NEG_SPAN>",
    "neg_end": "</NEG_SPAN>",
}

if os.environ.get("DISABLE_CUDNN", "").strip().lower() in {"1", "true", "yes", "on"}:
    torch.backends.cudnn.enabled = False


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got {value!r}")


def load_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    if yaml is None:
        raise ImportError("PyYAML is required for --config")
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("YAML config must contain a flat mapping")
    return payload


def explicit_cli_keys(argv: Sequence[str]) -> set[str]:
    keys: set[str] = set()
    for item in argv:
        if not item.startswith("--"):
            continue
        key = item[2:].split("=", 1)[0].replace("-", "_")
        keys.add(key)
    return keys


def merge_args(
    args: argparse.Namespace,
    config: Dict[str, Any],
    parser: argparse.ArgumentParser,
    explicit_keys: Optional[set[str]] = None,
):
    explicit_keys = explicit_keys or set()
    for key, value in config.items():
        if not hasattr(args, key):
            raise ValueError(f"Unknown config key: {key}")
        if key in explicit_keys:
            continue
        current = getattr(args, key)
        default = parser.get_default(key)
        if current is None or current == default:
            setattr(args, key, value)
    return args


def configure_logging(output_dir: str, level: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if int(os.environ.get("RANK", "0")) == 0:
        handlers.append(logging.FileHandler(Path(output_dir) / "train_span_scl.log", encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def is_primary_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def append_eos(ids: List[int], tokenizer) -> List[int]:
    if tokenizer.eos_token_id is not None and (not ids or ids[-1] != tokenizer.eos_token_id):
        return ids + [tokenizer.eos_token_id]
    return ids


def apply_chat_template(tokenizer, prompt: str, use_chat_template: bool) -> str:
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


def encode_lm_pair(
    tokenizer,
    prompt: str,
    target: str,
    max_input_length: int,
    max_output_length: int,
    use_chat_template: bool,
) -> Dict[str, List[int]]:
    prompt_ids = tokenizer(
        apply_chat_template(tokenizer, prompt, use_chat_template),
        add_special_tokens=False,
        truncation=True,
        max_length=max_input_length,
    )["input_ids"]
    target_ids = tokenizer(
        target,
        add_special_tokens=False,
        truncation=True,
        max_length=max_output_length,
    )["input_ids"]
    target_ids = append_eos(list(target_ids), tokenizer)
    return {
        "input_ids": list(prompt_ids) + target_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(target_ids)),
        "labels": [-100] * len(prompt_ids) + target_ids,
    }


def pad(seqs: Sequence[Sequence[int]], pad_id: int, side: str) -> torch.Tensor:
    max_len = max((len(seq) for seq in seqs), default=1)
    padded: List[List[int]] = []
    for seq in seqs:
        values = list(seq)
        diff = max_len - len(values)
        padding = [pad_id] * diff
        padded.append(padding + values if side == "left" else values + padding)
    return torch.tensor(padded, dtype=torch.long)


def parse_field(text: str, field: str) -> str:
    pattern = rf"^\[{re.escape(field)}\]\s*(.+?)\s*$"
    for line in str(text or "").splitlines():
        match = re.match(pattern, line.strip())
        if match:
            return match.group(1).strip()
    return ""


def load_records(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as stream:
        first = stream.read(1)
        stream.seek(0)
        if first == "[":
            payload = json.load(stream)
            if not isinstance(payload, list):
                raise ValueError(f"{path} must contain a JSON list or JSONL records")
            return payload
        for line in stream:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def relation_descriptions(schema_path: str) -> Dict[str, str]:
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    relations = schema.get("relation_types", {})
    if not isinstance(relations, dict):
        return {}
    return {str(key): str(value) for key, value in relations.items()}


def compact_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def text_chunks(text: str) -> List[str]:
    chunks: List[str] = []
    for part in re.split(r"(?<=[.;:])\s+|,\s+", compact_space(text)):
        part = part.strip()
        if 4 <= len(part) <= 180:
            chunks.append(part)
    words = compact_space(text).split()
    for width in (3, 5, 8):
        for index in range(0, max(len(words) - width + 1, 0), max(width // 2, 1)):
            chunks.append(" ".join(words[index:index + width]))
    return chunks


def choose_negative_span(record: Dict[str, Any], positive_span: str, rng: random.Random) -> str:
    source_text = compact_space(record.get("source_text", ""))
    forbidden = {
        compact_space(positive_span).lower(),
        compact_space((record.get("head_candidate") or {}).get("text", "")).lower(),
        compact_space((record.get("tail_candidate") or {}).get("text", "")).lower(),
    }
    candidates: List[str] = []
    for chunk in text_chunks(source_text):
        lowered = chunk.lower()
        if any(item and item in lowered for item in forbidden):
            continue
        if len(chunk.split()) <= 1 and len(chunk) < 8:
            continue
        candidates.append(chunk)
    if not candidates:
        candidates = [
            chunk for chunk in text_chunks(source_text)
            if compact_space(chunk).lower() != compact_space(positive_span).lower()
        ]
    return rng.choice(candidates) if candidates else source_text[:80]


def token_subsequence_mask(ids: List[int], sub_ids: List[int]) -> List[int]:
    mask = [0] * len(ids)
    if not sub_ids:
        return mask
    for index in range(0, len(ids) - len(sub_ids) + 1):
        if ids[index:index + len(sub_ids)] == sub_ids:
            for offset in range(len(sub_ids)):
                mask[index + offset] = 1
            return mask
    return mask


def marker_between_mask(tokenizer, ids: List[int], start_marker: str, end_marker: str) -> List[int]:
    start_ids = tokenizer(start_marker, add_special_tokens=False)["input_ids"]
    end_ids = tokenizer(end_marker, add_special_tokens=False)["input_ids"]
    mask = [0] * len(ids)
    if not start_ids or not end_ids:
        return mask

    start_at = -1
    for index in range(0, len(ids) - len(start_ids) + 1):
        if ids[index:index + len(start_ids)] == start_ids:
            start_at = index + len(start_ids)
            break
    if start_at < 0:
        return mask

    end_at = -1
    for index in range(start_at, len(ids) - len(end_ids) + 1):
        if ids[index:index + len(end_ids)] == end_ids:
            end_at = index
            break
    if end_at <= start_at:
        return mask

    for index in range(start_at, end_at):
        mask[index] = 1
    return mask


def encode_span_scl_row(
    tokenizer,
    relation_label: str,
    relation_description: str,
    positive_span: str,
    negative_span: str,
    max_length: int,
) -> Optional[Dict[str, List[int]]]:
    anchor_text = f"{relation_label}: {relation_description}".strip()
    prompt = (
        "[TASK] relation-anchor span contrast\n"
        f"[RELATION_ANCHOR] {MARKERS['anchor_start']} {anchor_text} {MARKERS['anchor_end']}\n"
        f"[POSITIVE_SPAN] {MARKERS['pos_start']} {positive_span} {MARKERS['pos_end']}\n"
        f"[NEGATIVE_SPAN] {MARKERS['neg_start']} {negative_span} {MARKERS['neg_end']}\n"
    )
    ids = tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
    anchor_mask = marker_between_mask(tokenizer, ids, MARKERS["anchor_start"], MARKERS["anchor_end"])
    pos_mask = marker_between_mask(tokenizer, ids, MARKERS["pos_start"], MARKERS["pos_end"])
    neg_mask = marker_between_mask(tokenizer, ids, MARKERS["neg_start"], MARKERS["neg_end"])
    if not any(anchor_mask) or not any(pos_mask) or not any(neg_mask):
        anchor_ids = tokenizer(anchor_text, add_special_tokens=False)["input_ids"]
        pos_ids = tokenizer(positive_span, add_special_tokens=False)["input_ids"]
        neg_ids = tokenizer(negative_span, add_special_tokens=False)["input_ids"]
        anchor_mask = token_subsequence_mask(ids, anchor_ids)
        pos_mask = token_subsequence_mask(ids, pos_ids)
        neg_mask = token_subsequence_mask(ids, neg_ids)
    if not any(anchor_mask) or not any(pos_mask) or not any(neg_mask):
        return None
    return {
        "span_input_ids": ids,
        "span_attention_mask": [1] * len(ids),
        "anchor_mask": anchor_mask,
        "pos_mask": pos_mask,
        "neg_mask": neg_mask,
    }


def build_span_scl_examples(
    train_path: str,
    schema_path: str,
    tokenizer,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    descriptions = relation_descriptions(schema_path)
    rng = random.Random(args.seed)
    rows: List[Dict[str, Any]] = []
    skipped = 0
    label_counts: Dict[str, int] = {}
    for record in load_records(train_path):
        if record.get("task_type") != "re_pair_evidence_oracle":
            continue
        if record.get("evidence_status") != "accepted":
            continue
        label = str(record.get("pair_label") or record.get("relation_to_justify") or "")
        if not label or label == NO_RELATION:
            continue
        target = str(record.get("target_text") or "")
        positive_span = parse_field(target, "TRIGGER") or parse_field(target, "EVIDENCE_PASSAGE")
        positive_span = compact_space(positive_span)
        if not positive_span or positive_span == "NONE":
            skipped += 1
            continue
        negative_span = choose_negative_span(record, positive_span, rng)
        encoded = encode_span_scl_row(
            tokenizer=tokenizer,
            relation_label=label,
            relation_description=descriptions.get(label, ""),
            positive_span=positive_span,
            negative_span=negative_span,
            max_length=args.span_scl_max_length,
        )
        if encoded is None:
            skipped += 1
            continue
        encoded.update({
            "span_weight": float(record.get("loss_weight", 1.0)),
            "pair_label": label,
            "source_id": record.get("source_id"),
        })
        rows.append(encoded)
        label_counts[label] = label_counts.get(label, 0) + 1
        if args.max_span_scl_samples is not None and len(rows) >= args.max_span_scl_samples:
            break
    return rows, {
        "format": "relation_anchor_span_scl_v1",
        "span_scl_examples": len(rows),
        "skipped": skipped,
        "pair_label_counts": dict(sorted(label_counts.items())),
        "negative_sampling": "same-source non-entity/non-trigger text chunks",
    }


class SpanSCLDataset(Dataset):
    def __init__(
        self,
        sft_examples: Sequence[Dict[str, Any]],
        span_examples: Sequence[Dict[str, Any]],
        tokenizer,
        args: argparse.Namespace,
    ):
        self.rows: List[Dict[str, Any]] = []
        sft_rows: List[Dict[str, Any]] = []
        for row in sft_examples:
            supervision_weight = (
                args.predict_loss_weight
                if row.get("supervision_type") == "predict"
                else args.evidence_loss_weight
            )
            family_weight = args.ner_loss_weight if row.get("task_family") == "ner" else args.re_loss_weight
            sample_weight = float(row.get("loss_weight", 1.0)) * supervision_weight * family_weight
            if sample_weight <= 0:
                continue
            encoded = encode_lm_pair(
                tokenizer,
                prompt=str(row["model_input"]),
                target=str(row["target_text"]),
                max_input_length=args.max_input_length,
                max_output_length=args.max_output_length,
                use_chat_template=args.use_chat_template,
            )
            encoded["sample_weight"] = sample_weight
            sft_rows.append(encoded)

        if not sft_rows:
            raise ValueError("No SFT examples were loaded.")

        frequency_scale = len(span_examples) / len(sft_rows) if span_examples else 0.0
        for index, row in enumerate(sft_rows):
            mixed = dict(row)
            if span_examples:
                span = dict(span_examples[index % len(span_examples)])
                span["span_frequency_scale"] = frequency_scale
                mixed.update(span)
            self.rows.append(mixed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.rows[index]


class SpanSCLCollator:
    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id
        self.side = tokenizer.padding_side
        if self.pad_id is None:
            raise ValueError("Tokenizer requires pad_token_id")

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch: Dict[str, torch.Tensor] = {
            "input_ids": pad([f["input_ids"] for f in features], self.pad_id, self.side),
            "attention_mask": pad([f["attention_mask"] for f in features], 0, self.side),
            "labels": pad([f["labels"] for f in features], -100, self.side),
            "sample_weight": torch.tensor([float(f["sample_weight"]) for f in features], dtype=torch.float),
        }
        span_features = [f for f in features if "span_input_ids" in f]
        batch["span_count"] = torch.tensor(len(span_features), dtype=torch.long)
        if span_features:
            batch["span_input_ids"] = pad([f["span_input_ids"] for f in span_features], self.pad_id, self.side)
            batch["span_attention_mask"] = pad([f["span_attention_mask"] for f in span_features], 0, self.side)
            batch["anchor_mask"] = pad([f["anchor_mask"] for f in span_features], 0, self.side).bool()
            batch["pos_mask"] = pad([f["pos_mask"] for f in span_features], 0, self.side).bool()
            batch["neg_mask"] = pad([f["neg_mask"] for f in span_features], 0, self.side).bool()
            batch["span_weight"] = torch.tensor([float(f.get("span_weight", 1.0)) for f in span_features], dtype=torch.float)
            batch["span_frequency_scale"] = torch.tensor(
                [float(f.get("span_frequency_scale", 1.0)) for f in span_features],
                dtype=torch.float,
            )
        return batch


def per_example_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = logits[:, :-1, :].contiguous()
    labels = labels[:, 1:].contiguous()
    losses = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(labels.size(0), -1)
    valid = labels.ne(-100)
    return losses.sum(dim=1) / valid.sum(dim=1).clamp_min(1)


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(hidden.device, dtype=hidden.dtype).unsqueeze(-1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


class SpanSCLTrainer(Trainer):
    def __init__(self, *args, span_scl_loss_weight: float, span_scl_temperature: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.span_scl_loss_weight = span_scl_loss_weight
        self.span_scl_temperature = span_scl_temperature

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        span_count = int(inputs.pop("span_count").item()) if "span_count" in inputs else 0
        span_payload = {}
        for key in (
            "span_input_ids",
            "span_attention_mask",
            "anchor_mask",
            "pos_mask",
            "neg_mask",
            "span_weight",
            "span_frequency_scale",
        ):
            if key in inputs:
                span_payload[key] = inputs.pop(key)

        weights = inputs.pop("sample_weight")
        labels = inputs["labels"]
        outputs = model(**inputs)
        nll = per_example_nll(outputs.logits, labels)
        weights = weights.to(nll.device, dtype=nll.dtype)
        loss_sft = (nll * weights).sum() / weights.sum().clamp_min(1e-8)
        total = loss_sft

        if span_count > 0 and self.span_scl_loss_weight > 0:
            span_outputs = model(
                input_ids=span_payload["span_input_ids"],
                attention_mask=span_payload["span_attention_mask"],
                output_hidden_states=True,
                use_cache=False,
            )
            hidden = span_outputs.hidden_states[-1]
            anchor = F.normalize(masked_mean(hidden, span_payload["anchor_mask"]), dim=-1)
            pos = F.normalize(masked_mean(hidden, span_payload["pos_mask"]), dim=-1)
            neg = F.normalize(masked_mean(hidden, span_payload["neg_mask"]), dim=-1)
            logits = torch.stack(
                [
                    (anchor * pos).sum(dim=-1),
                    (anchor * neg).sum(dim=-1),
                ],
                dim=-1,
            ) / max(self.span_scl_temperature, 1e-6)
            targets = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
            cl = F.cross_entropy(logits, targets, reduction="none")
            span_weights = span_payload["span_weight"].to(cl.device, dtype=cl.dtype)
            frequency_scale = span_payload["span_frequency_scale"].to(cl.device, dtype=cl.dtype).mean()
            loss_span = (cl * span_weights).sum() / span_weights.sum().clamp_min(1e-8)
            total = total + self.span_scl_loss_weight * frequency_scale * loss_span

        return (total, outputs) if return_outputs else total


class LossLogCallback(transformers.TrainerCallback):
    def __init__(self, output_dir: str):
        self.path = Path(output_dir) / "loss_span_scl.jsonl"

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_local_process_zero or not logs:
            return
        payload: Dict[str, Any] = {"step": int(state.global_step)}
        for key, value in logs.items():
            try:
                payload[key] = float(value)
            except Exception:
                payload[key] = value
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


def filter_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    params = set(inspect.signature(cls.__init__).parameters)
    if "eval_strategy" in kwargs and "eval_strategy" not in params and "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return {key: value for key, value in kwargs.items() if key in params and value is not None}


def load_model_and_tokenizer(args: argparse.Namespace):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=False,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS.values())})

    dtype = torch.float16 if args.fp16 and torch.cuda.is_available() else None
    if args.bf16 and torch.cuda.is_available():
        dtype = torch.bfloat16
    load_kwargs: Dict[str, Any] = {"trust_remote_code": args.trust_remote_code, "low_cpu_mem_usage": True}
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(args.model_name, **load_kwargs)
    model.resize_token_embeddings(len(tokenizer))

    if args.use_lora:
        if get_peft_model is None or LoraConfig is None or TaskType is None:
            raise ImportError("PEFT is required for --use_lora")
        targets = [item.strip() for item in args.lora_target_modules.split(",") if item.strip()]
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=targets,
                bias="none",
            ),
        )
        if is_primary_process() and hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()

    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    return model, tokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Pair-RE with relation-anchor span-SCL.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--train_path", default=None)
    parser.add_argument("--val_path", default=None)
    parser.add_argument("--schema_path", default=None)
    parser.add_argument("--output_dir", default="artifacts/checkpoints/pair_re/stage2_pair_re_span_scl_qwen35_2b")
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--trust_remote_code", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--attn_implementation", default=None)
    parser.add_argument("--use_chat_template", type=str2bool, nargs="?", const=True, default=True)

    parser.add_argument("--training_mode", default="gold_plus_evidence", choices=["gold_only", "gold_plus_evidence", "evidence_only"])
    parser.add_argument("--predict_loss_weight", type=float, default=1.0)
    parser.add_argument("--evidence_loss_weight", type=float, default=0.3)
    parser.add_argument("--ner_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_positive_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_negative_loss_weight", type=float, default=0.5)
    parser.add_argument("--span_scl_loss_weight", type=float, default=0.1)
    parser.add_argument("--span_scl_temperature", type=float, default=0.07)
    parser.add_argument("--span_scl_max_length", type=int, default=512)

    parser.add_argument("--max_input_length", type=int, default=1536)
    parser.add_argument("--max_output_length", type=int, default=1024)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--max_span_scl_samples", type=int, default=None)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_strategy", default="no", choices=["no", "steps", "epoch"])
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_strategy", default="epoch", choices=["no", "steps", "epoch"])
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--resume_from_checkpoint", default=None)

    parser.add_argument("--fp16", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--bf16", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--gradient_checkpointing", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")

    parser.add_argument("--use_lora", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--merge_lora_after_train", type=str2bool, nargs="?", const=True, default=False)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args = merge_args(args, load_config(args.config), parser, explicit_cli_keys(sys.argv[1:]))
    if not args.train_path:
        raise ValueError("--train_path is required")
    if not args.schema_path:
        raise ValueError("--schema_path is required")
    if not args.model_name:
        raise ValueError("--model_name is required")
    if args.fp16 and args.bf16:
        raise ValueError("--fp16 and --bf16 cannot both be true")

    configure_logging(args.output_dir, args.log_level)
    set_seed(args.seed)
    LOGGER.info("Arguments: %s", vars(args))

    model, tokenizer = load_model_and_tokenizer(args)

    sft_examples, sft_report = load_train_examples(
        path=args.train_path,
        schema_path=args.schema_path,
        training_mode=args.training_mode,
        re_positive_loss_weight=args.re_positive_loss_weight,
        re_negative_loss_weight=args.re_negative_loss_weight,
    )
    if args.max_train_samples is not None:
        rng = random.Random(args.seed)
        sft_examples = list(sft_examples)
        rng.shuffle(sft_examples)
        sft_examples = sft_examples[:args.max_train_samples]

    val_examples: List[Dict[str, Any]] = []
    val_report: Optional[Dict[str, Any]] = None
    if args.val_path:
        val_examples, val_report = raw_prediction_records(
            args.val_path,
            args.schema_path,
            split_name="val",
        )
        if args.max_eval_samples is not None and len(val_examples) > args.max_eval_samples:
            rng = random.Random(args.seed)
            val_examples = list(val_examples)
            rng.shuffle(val_examples)
            val_examples = val_examples[:args.max_eval_samples]
            val_report["limited_prediction_examples"] = len(val_examples)

    span_examples, span_report = build_span_scl_examples(args.train_path, args.schema_path, tokenizer, args)
    if args.span_scl_loss_weight <= 0:
        span_examples = []
        span_report["disabled_reason"] = "span_scl_loss_weight <= 0"
    if args.span_scl_loss_weight > 0 and not span_examples:
        raise ValueError("span_scl_loss_weight > 0 but no span-SCL examples were built")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    report_payload: Dict[str, Any] = {"sft": sft_report, "span_scl": span_report}
    if val_report is not None:
        report_payload["val"] = val_report
    Path(args.output_dir, "data_reports.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    LOGGER.info("Loaded SFT=%d, span-SCL=%d, val=%s", len(sft_examples), len(span_examples), len(val_examples) if val_examples else "none")

    dataset = SpanSCLDataset(sft_examples, span_examples, tokenizer, args)
    eval_dataset = SpanSCLDataset(val_examples, [], tokenizer, args) if val_examples else None
    eval_strategy = args.eval_strategy if eval_dataset is not None else "no"
    collator = SpanSCLCollator(tokenizer)
    training_args = TrainingArguments(**filter_kwargs(TrainingArguments, {
        "output_dir": args.output_dir,
        "num_train_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "logging_steps": args.logging_steps,
        "eval_strategy": eval_strategy,
        "eval_steps": args.eval_steps if eval_strategy == "steps" else None,
        "save_strategy": args.save_strategy,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "load_best_model_at_end": eval_strategy != "no" and args.save_strategy == eval_strategy,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "fp16": args.fp16 and torch.cuda.is_available(),
        "bf16": args.bf16 and torch.cuda.is_available(),
        "gradient_checkpointing": args.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "dataloader_num_workers": args.dataloader_num_workers,
        "remove_unused_columns": False,
        "report_to": [] if args.report_to == "none" else args.report_to.split(","),
        "logging_dir": str(Path(args.output_dir) / "logs"),
        "ddp_find_unused_parameters": False,
        "seed": args.seed,
        "data_seed": args.seed,
    }))
    trainer = SpanSCLTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        span_scl_loss_weight=args.span_scl_loss_weight,
        span_scl_temperature=args.span_scl_temperature,
        callbacks=[LossLogCallback(args.output_dir)],
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    final_dir = Path(args.output_dir) / "final"
    if is_primary_process():
        final_dir.mkdir(parents=True, exist_ok=True)
        if args.use_lora and args.merge_lora_after_train and hasattr(trainer.model, "merge_and_unload"):
            merged = trainer.model.merge_and_unload()
            merged.save_pretrained(str(final_dir), safe_serialization=True)
        else:
            trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        LOGGER.info("Saved final model to %s", final_dir)


if __name__ == "__main__":
    main()
