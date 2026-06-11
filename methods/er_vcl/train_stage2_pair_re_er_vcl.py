#!/usr/bin/env python3
"""Continue Pair-RE training with Entity-Relation representation contrastive learning."""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

PAIR_RE_DIR = Path(__file__).resolve().parents[1] / "pair_re"
if str(PAIR_RE_DIR) not in sys.path:
    sys.path.insert(0, str(PAIR_RE_DIR))

from data_loader_stage2_pair_re import load_train_examples

try:
    import yaml
except ImportError:
    yaml = None

try:
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
except ImportError:
    LoraConfig = None
    PeftModel = None
    TaskType = None
    get_peft_model = None

LOGGER = logging.getLogger("train_stage2_pair_re_er_vcl")
NO_RELATION = "NO_RELATION"
NO_ENTITY = "NO_ENTITY"


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected bool, got {value!r}")


def configure_logging(output_dir: str, level: str = "INFO") -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler()]
    if int(os.environ.get("RANK", "0")) == 0:
        handlers.append(logging.FileHandler(Path(output_dir) / "train_er_vcl.log", encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def load_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    if yaml is None:
        raise ImportError("PyYAML is required for --config")
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def merge_args(args: argparse.Namespace, config: Dict[str, Any], parser: argparse.ArgumentParser) -> argparse.Namespace:
    for key, value in config.items():
        if not hasattr(args, key):
            continue
        current = getattr(args, key)
        default = parser.get_default(key)
        if current is None or current == default:
            setattr(args, key, value)
    return args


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


def encode_lm_pair(tokenizer, prompt: str, target: str, max_input_length: int, max_output_length: int, use_chat_template: bool) -> Dict[str, List[int]]:
    formatted_prompt = apply_chat_template(tokenizer, prompt, use_chat_template)
    prompt_ids = tokenizer(
        formatted_prompt,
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


def encode_query(tokenizer, prompt: str, max_length: int, use_chat_template: bool) -> Dict[str, List[int]]:
    formatted = apply_chat_template(tokenizer, prompt, use_chat_template)
    ids = tokenizer(
        formatted,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )["input_ids"]
    return {"input_ids": list(ids), "attention_mask": [1] * len(ids)}


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def schema_text(label: str, description: str, kind: str) -> str:
    if kind == "entity":
        return f"[ENTITY_SCHEMA]\n{label}: {description}"
    return f"[RELATION_SCHEMA]\n{label}: {description}"


def pad(seqs: List[List[int]], pad_id: int, side: str) -> torch.Tensor:
    max_len = max((len(seq) for seq in seqs), default=1)
    padded = []
    for seq in seqs:
        diff = max_len - len(seq)
        if side == "left":
            padded.append([pad_id] * diff + list(seq))
        else:
            padded.append(list(seq) + [pad_id] * diff)
    return torch.tensor(padded, dtype=torch.long)


class ERVCLDataset(Dataset):
    def __init__(
        self,
        sft_examples: Sequence[Dict[str, Any]],
        cl_examples: Sequence[Dict[str, Any]],
        tokenizer,
        args: argparse.Namespace,
    ):
        sft_rows: List[Dict[str, Any]] = []
        for row in sft_examples:
            supervision_weight = args.predict_loss_weight if row.get("supervision_type") == "predict" else args.evidence_loss_weight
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
            encoded.update({
                "sample_weight": sample_weight,
                "task_type": row.get("task_type"),
                "source_id": row.get("source_id"),
            })
            sft_rows.append(encoded)

        cl_rows: List[Dict[str, Any]] = []
        for row in cl_examples:
            kind = row.get("contrastive_kind")
            if kind == "entity" and args.entity_scl_weight <= 0:
                continue
            if kind == "relation" and args.relation_scl_weight <= 0:
                continue
            encoded = encode_query(
                tokenizer,
                prompt=str(row["query_input"]),
                max_length=args.max_contrastive_length,
                use_chat_template=args.use_chat_template,
            )
            encoded.update({
                "contrastive_kind": kind,
                "label": row.get("label"),
                "weight": float(row.get("weight", 1.0)),
                "source_id": row.get("source_id"),
            })
            cl_rows.append(encoded)

        if not sft_rows:
            raise ValueError("No SFT rows were loaded.")
        if not cl_rows:
            raise ValueError("No ER-VCL contrastive rows were loaded.")

        self.rows: List[Dict[str, Any]] = []
        cl_frequency_scale = len(cl_rows) / len(sft_rows)
        for index, sft_row in enumerate(sft_rows):
            mixed = dict(sft_row)
            cl_row = cl_rows[index % len(cl_rows)]
            mixed.update({
                "cl_input_ids": cl_row["input_ids"],
                "cl_attention_mask": cl_row["attention_mask"],
                "contrastive_kind": cl_row["contrastive_kind"],
                "contrastive_label": cl_row["label"],
                "contrastive_weight": cl_row["weight"],
                "contrastive_frequency_scale": cl_frequency_scale,
            })
            self.rows.append(mixed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.rows[index]


class ERVCLCollator:
    def __init__(self, tokenizer, entity_label_to_id: Dict[str, int], relation_label_to_id: Dict[str, int]):
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id
        self.side = tokenizer.padding_side
        self.entity_label_to_id = entity_label_to_id
        self.relation_label_to_id = relation_label_to_id
        if self.pad_id is None:
            raise ValueError("Tokenizer requires pad_token_id")

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch: Dict[str, Any] = {
            "sft_input_ids": pad([f["input_ids"] for f in features], self.pad_id, self.side),
            "sft_attention_mask": pad([f["attention_mask"] for f in features], 0, self.side),
            "sft_labels": pad([f["labels"] for f in features], -100, self.side),
            "sft_weights": torch.tensor([float(f["sample_weight"]) for f in features], dtype=torch.float),
            "cl_input_ids": pad([f["cl_input_ids"] for f in features], self.pad_id, self.side),
            "cl_attention_mask": pad([f["cl_attention_mask"] for f in features], 0, self.side),
            "cl_weights": torch.tensor([float(f["contrastive_weight"]) for f in features], dtype=torch.float),
            "cl_frequency_scale": torch.tensor([float(f["contrastive_frequency_scale"]) for f in features], dtype=torch.float),
        }
        kind_ids = []
        label_ids = []
        for f in features:
            kind = f["contrastive_kind"]
            kind_ids.append(0 if kind == "entity" else 1)
            if kind == "entity":
                label_ids.append(self.entity_label_to_id[str(f["contrastive_label"])])
            else:
                label_ids.append(self.relation_label_to_id[str(f["contrastive_label"])])
        batch["cl_kind_ids"] = torch.tensor(kind_ids, dtype=torch.long)
        batch["cl_label_ids"] = torch.tensor(label_ids, dtype=torch.long)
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


def mean_pool_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.to(hidden.device, dtype=hidden.dtype).unsqueeze(-1)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
    return F.normalize(pooled, p=2, dim=-1)


class ERVCLTrainer(Trainer):
    def __init__(
        self,
        *args,
        entity_scl_weight: float,
        relation_scl_weight: float,
        contrastive_temperature: float,
        entity_schema_tensors: Dict[str, torch.Tensor],
        relation_schema_tensors: Dict[str, torch.Tensor],
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.entity_scl_weight = entity_scl_weight
        self.relation_scl_weight = relation_scl_weight
        self.contrastive_temperature = contrastive_temperature
        self.entity_schema_tensors = entity_schema_tensors
        self.relation_schema_tensors = relation_schema_tensors

    def schema_representations(self, model, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = tensors["input_ids"].to(model.device)
        attention_mask = tensors["attention_mask"].to(model.device)
        out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        return mean_pool_hidden(out.hidden_states[-1], attention_mask)

    def compute_cl_loss(
        self,
        model,
        query_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor,
        label_ids: torch.Tensor,
        weights: torch.Tensor,
        schema_tensors: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        query_out = model(
            input_ids=query_input_ids,
            attention_mask=query_attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        query_rep = mean_pool_hidden(query_out.hidden_states[-1], query_attention_mask)
        schema_rep = self.schema_representations(model, schema_tensors)
        logits = torch.matmul(query_rep, schema_rep.T) / self.contrastive_temperature
        losses = F.cross_entropy(logits, label_ids.to(logits.device), reduction="none")
        weights = weights.to(losses.device, dtype=losses.dtype)
        return (losses * weights).sum() / weights.sum().clamp_min(1e-8)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        sft_inputs = {
            "input_ids": inputs["sft_input_ids"],
            "attention_mask": inputs["sft_attention_mask"],
            "labels": inputs["sft_labels"],
        }
        out = model(**sft_inputs)
        nll = per_example_nll(out.logits, inputs["sft_labels"])
        sft_weights = inputs["sft_weights"].to(nll.device, dtype=nll.dtype)
        loss_sft = (nll * sft_weights).sum() / sft_weights.sum().clamp_min(1e-8)
        total = loss_sft

        kind_ids = inputs["cl_kind_ids"]
        freq = inputs["cl_frequency_scale"].to(loss_sft.device, dtype=loss_sft.dtype).mean()
        if self.entity_scl_weight > 0 and torch.any(kind_ids == 0):
            mask = kind_ids == 0
            loss_ent = self.compute_cl_loss(
                model,
                inputs["cl_input_ids"][mask],
                inputs["cl_attention_mask"][mask],
                inputs["cl_label_ids"][mask],
                inputs["cl_weights"][mask],
                self.entity_schema_tensors,
            )
            total = total + self.entity_scl_weight * freq * loss_ent
        if self.relation_scl_weight > 0 and torch.any(kind_ids == 1):
            mask = kind_ids == 1
            loss_rel = self.compute_cl_loss(
                model,
                inputs["cl_input_ids"][mask],
                inputs["cl_attention_mask"][mask],
                inputs["cl_label_ids"][mask],
                inputs["cl_weights"][mask],
                self.relation_schema_tensors,
            )
            total = total + self.relation_scl_weight * freq * loss_rel

        return (total, out) if return_outputs else total


def load_model(args: argparse.Namespace):
    dtype = torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else None)
    load_kwargs: Dict[str, Any] = {"trust_remote_code": args.trust_remote_code, "low_cpu_mem_usage": True}
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation

    if args.adapter_path:
        if PeftModel is None:
            raise ImportError("PEFT is required for --adapter_path")
        tokenizer = AutoTokenizer.from_pretrained(args.base_model_name, use_fast=False, trust_remote_code=args.trust_remote_code)
        base_model = AutoModelForCausalLM.from_pretrained(args.base_model_name, **load_kwargs)
        model = PeftModel.from_pretrained(base_model, args.adapter_path, is_trainable=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False, trust_remote_code=args.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(args.model_name, **load_kwargs)
        if args.use_lora:
            if get_peft_model is None or LoraConfig is None:
                raise ImportError("PEFT is required for --use_lora")
            target_modules = [item.strip() for item in args.lora_target_modules.split(",") if item.strip()]
            model = get_peft_model(
                model,
                LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=args.lora_dropout,
                    target_modules=target_modules,
                ),
            )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if hasattr(model, "print_trainable_parameters") and int(os.environ.get("RANK", "0")) == 0:
        model.print_trainable_parameters()
    return model, tokenizer


def encode_schema_bank(tokenizer, schema_texts: List[str], max_length: int, use_chat_template: bool, pad_id: int, side: str) -> Dict[str, torch.Tensor]:
    encoded = [encode_query(tokenizer, text, max_length=max_length, use_chat_template=use_chat_template) for text in schema_texts]
    return {
        "input_ids": pad([item["input_ids"] for item in encoded], pad_id, side),
        "attention_mask": pad([item["attention_mask"] for item in encoded], 0, side),
    }


class LossLogCallback(transformers.TrainerCallback):
    def __init__(self, output_dir: str):
        self.path = Path(output_dir) / "loss_er_vcl.jsonl"

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_local_process_zero or not logs:
            return
        payload = {"step": int(state.global_step)}
        for key, value in logs.items():
            try:
                payload[key] = float(value)
            except Exception:
                payload[key] = value
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def filter_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    params = set(inspect.signature(cls.__init__).parameters)
    if "eval_strategy" in kwargs and "eval_strategy" not in params and "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return {k: v for k, v in kwargs.items() if k in params and v is not None}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Pair-RE + ER-VCL.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--base_model_name", default=None)
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--train_path", default=None)
    parser.add_argument("--er_vcl_path", default=None)
    parser.add_argument("--schema_path", default=None)
    parser.add_argument("--output_dir", default="artifacts/checkpoints/pair_re/stage2_pair_re_er_vcl")

    parser.add_argument("--training_mode", default="gold_plus_evidence", choices=["gold_only", "gold_plus_evidence", "evidence_only"])
    parser.add_argument("--predict_loss_weight", type=float, default=1.0)
    parser.add_argument("--evidence_loss_weight", type=float, default=0.3)
    parser.add_argument("--ner_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_positive_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_negative_loss_weight", type=float, default=0.5)

    parser.add_argument("--entity_scl_weight", type=float, default=0.05)
    parser.add_argument("--relation_scl_weight", type=float, default=0.05)
    parser.add_argument("--contrastive_temperature", type=float, default=0.07)
    parser.add_argument("--max_contrastive_length", type=int, default=1024)
    parser.add_argument("--max_schema_length", type=int, default=256)

    parser.add_argument("--max_input_length", type=int, default=2048)
    parser.add_argument("--max_output_length", type=int, default=1024)
    parser.add_argument("--use_chat_template", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--trust_remote_code", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--attn_implementation", default=None)

    parser.add_argument("--use_lora", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_epochs", type=float, default=1.0)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--save_strategy", default="epoch")
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--val_path", default=None)
    parser.add_argument("--bf16", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--fp16", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--gradient_checkpointing", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--log_level", default="INFO")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args = merge_args(args, load_config(args.config), parser)

    for field in ("train_path", "er_vcl_path", "schema_path"):
        if not getattr(args, field):
            raise ValueError(f"--{field} is required")
    if args.adapter_path and not args.base_model_name:
        raise ValueError("--base_model_name is required with --adapter_path")
    if not args.adapter_path and not args.model_name:
        raise ValueError("Provide --adapter_path + --base_model_name or --model_name")

    configure_logging(args.output_dir, args.log_level)
    set_seed(args.seed)

    sft_examples, sft_report = load_train_examples(
        path=args.train_path,
        schema_path=args.schema_path,
        training_mode=args.training_mode,
        re_positive_loss_weight=args.re_positive_loss_weight,
        re_negative_loss_weight=args.re_negative_loss_weight,
    )
    cl_examples = load_jsonl(args.er_vcl_path)
    schema = json.loads(Path(args.schema_path).read_text(encoding="utf-8"))
    entity_labels = list(schema.get("entity_types", {}).keys())
    if any(row.get("contrastive_kind") == "entity" and row.get("label") == NO_ENTITY for row in cl_examples):
        entity_labels.append(NO_ENTITY)
    relation_labels = list(schema.get("relation_types", {}).keys()) + [NO_RELATION]
    entity_label_to_id = {label: index for index, label in enumerate(entity_labels)}
    relation_label_to_id = {label: index for index, label in enumerate(relation_labels)}

    invalid = [
        row
        for row in cl_examples
        if (row.get("contrastive_kind") == "entity" and row.get("label") not in entity_label_to_id)
        or (row.get("contrastive_kind") == "relation" and row.get("label") not in relation_label_to_id)
    ]
    if invalid:
        raise ValueError(f"Found {len(invalid)} ER-VCL rows with labels missing from schema.")

    reports = {
        "sft": sft_report,
        "er_vcl": {
            "path": args.er_vcl_path,
            "loaded_rows": len(cl_examples),
            "entity_rows": sum(1 for row in cl_examples if row.get("contrastive_kind") == "entity"),
            "relation_rows": sum(1 for row in cl_examples if row.get("contrastive_kind") == "relation"),
            "entity_labels": entity_labels,
            "relation_labels": relation_labels,
        },
    }
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir, "data_reports.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Loaded SFT=%d, ER-VCL=%d", len(sft_examples), len(cl_examples))

    model, tokenizer = load_model(args)
    dataset = ERVCLDataset(sft_examples, cl_examples, tokenizer, args)
    collator = ERVCLCollator(tokenizer, entity_label_to_id, relation_label_to_id)

    entity_schema_texts = []
    for label in entity_labels:
        description = schema["entity_types"].get(
            label,
            "not a valid entity mention from the target entity schema.",
        )
        entity_schema_texts.append(schema_text(label, description, "entity"))
    relation_schema_texts = [
        schema_text(
            label,
            schema["relation_types"].get(label, "no explicit target-schema relation is supported for this ordered mention pair."),
            "relation",
        )
        for label in relation_labels
    ]
    entity_schema_tensors = encode_schema_bank(tokenizer, entity_schema_texts, args.max_schema_length, args.use_chat_template, tokenizer.pad_token_id, tokenizer.padding_side)
    relation_schema_tensors = encode_schema_bank(tokenizer, relation_schema_texts, args.max_schema_length, args.use_chat_template, tokenizer.pad_token_id, tokenizer.padding_side)

    training_args = TrainingArguments(**filter_kwargs(TrainingArguments, {
        "output_dir": args.output_dir,
        "num_train_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "save_strategy": args.save_strategy,
        "save_total_limit": args.save_total_limit,
        "logging_steps": args.logging_steps,
        "bf16": args.bf16,
        "fp16": args.fp16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "dataloader_num_workers": args.dataloader_num_workers,
        "report_to": [] if args.report_to == "none" else args.report_to.split(","),
        "remove_unused_columns": False,
        "ddp_find_unused_parameters": False,
        "logging_dir": str(Path(args.output_dir) / "logs"),
    }))

    trainer = ERVCLTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        entity_scl_weight=args.entity_scl_weight,
        relation_scl_weight=args.relation_scl_weight,
        contrastive_temperature=args.contrastive_temperature,
        entity_schema_tensors=entity_schema_tensors,
        relation_schema_tensors=relation_schema_tensors,
        callbacks=[LossLogCallback(args.output_dir)],
    )
    trainer.train()

    final_dir = Path(args.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    LOGGER.info("Saved final model to %s", final_dir)


if __name__ == "__main__":
    main()
