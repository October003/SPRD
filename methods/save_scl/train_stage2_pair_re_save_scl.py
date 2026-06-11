#!/usr/bin/env python3
"""Continue training Pair-RE + Evidence with offline SAVE-SCL.

SAVE-SCL loss:
    NLL_pos = -log P(Teacher verified evidence | x)
    NLL_neg = -log P(Student negative evidence | x)
    L_scl   = w * max(0, margin + NLL_pos - NLL_neg)

The negative evidence is NOT a CE target.  It is only used to make the
model assign lower probability to unsupported student-generated evidence.
"""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from data_loader_stage2_save_scl import load_sft_and_save_scl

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

LOGGER = logging.getLogger("train_stage2_pair_re_save_scl")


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
        handlers.append(logging.FileHandler(Path(output_dir) / "train_save_scl.log", encoding="utf-8"))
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


def merge_args(
    args: argparse.Namespace,
    config: Dict[str, Any],
    parser: argparse.ArgumentParser,
) -> argparse.Namespace:
    for key, value in config.items():
        if not hasattr(args, key):
            continue
        current = getattr(args, key)
        default = parser.get_default(key)
        # Config overrides parser defaults; explicit CLI values still win.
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


def encode_lm_pair(
    tokenizer,
    prompt: str,
    target: str,
    max_input_length: int,
    max_output_length: int,
    use_chat_template: bool,
) -> Dict[str, List[int]]:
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


class SaveSCLDataset(Dataset):
    def __init__(
        self,
        sft_examples: Sequence[Dict[str, Any]],
        scl_examples: Sequence[Dict[str, Any]],
        tokenizer,
        args: argparse.Namespace,
    ):
        sft_rows: List[Dict[str, Any]] = []
        scl_rows: List[Dict[str, Any]] = []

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
            encoded.update({
                "sample_weight": sample_weight,
                "task_type": row.get("task_type"),
                "source_id": row.get("source_id"),
            })
            sft_rows.append(encoded)

        for row in scl_examples:
            positive = encode_lm_pair(
                tokenizer,
                prompt=str(row["model_input"]),
                target=str(row["positive_target"]),
                max_input_length=args.max_input_length,
                max_output_length=args.max_output_length,
                use_chat_template=args.use_chat_template,
            )
            negative = encode_lm_pair(
                tokenizer,
                prompt=str(row["model_input"]),
                target=str(row["negative_target"]),
                max_input_length=args.max_input_length,
                max_output_length=args.max_output_length,
                use_chat_template=args.use_chat_template,
            )
            scl_rows.append({
                "pos_input_ids": positive["input_ids"],
                "pos_attention_mask": positive["attention_mask"],
                "pos_labels": positive["labels"],
                "neg_input_ids": negative["input_ids"],
                "neg_attention_mask": negative["attention_mask"],
                "neg_labels": negative["labels"],
                "contrastive_weight": float(row.get("contrastive_weight", 1.0)),
                "pair_label": row.get("pair_label"),
                "source_id": row.get("source_id"),
            })

        if not sft_rows:
            raise ValueError("No SFT rows were loaded; SAVE-SCL training requires ordinary SFT supervision.")

        self.rows: List[Dict[str, Any]] = []
        scl_frequency_scale = (len(scl_rows) / len(sft_rows)) if scl_rows else 0.0
        for index, sft_row in enumerate(sft_rows):
            mixed = dict(sft_row)
            if scl_rows:
                mixed.update(scl_rows[index % len(scl_rows)])
                mixed["contrastive_frequency_scale"] = scl_frequency_scale
            self.rows.append(mixed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.rows[index]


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


class SaveSCLCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id
        self.side = tokenizer.padding_side
        if self.pad_id is None:
            raise ValueError("Tokenizer requires pad_token_id")

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        sft = [f for f in features if "input_ids" in f]
        scl = [f for f in features if "pos_input_ids" in f]
        batch: Dict[str, Any] = {
            "sft_count": len(sft),
            "scl_count": len(scl),
        }
        if sft:
            batch["sft_input_ids"] = pad([f["input_ids"] for f in sft], self.pad_id, self.side)
            batch["sft_attention_mask"] = pad([f["attention_mask"] for f in sft], 0, self.side)
            batch["sft_labels"] = pad([f["labels"] for f in sft], -100, self.side)
            batch["sft_weights"] = torch.tensor([float(f["sample_weight"]) for f in sft], dtype=torch.float)
        if scl:
            batch["pos_input_ids"] = pad([f["pos_input_ids"] for f in scl], self.pad_id, self.side)
            batch["pos_attention_mask"] = pad([f["pos_attention_mask"] for f in scl], 0, self.side)
            batch["pos_labels"] = pad([f["pos_labels"] for f in scl], -100, self.side)
            batch["neg_input_ids"] = pad([f["neg_input_ids"] for f in scl], self.pad_id, self.side)
            batch["neg_attention_mask"] = pad([f["neg_attention_mask"] for f in scl], 0, self.side)
            batch["neg_labels"] = pad([f["neg_labels"] for f in scl], -100, self.side)
            batch["contrastive_weights"] = torch.tensor([float(f["contrastive_weight"]) for f in scl], dtype=torch.float)
            batch["contrastive_frequency_scale"] = torch.tensor(
                [float(f.get("contrastive_frequency_scale", 1.0)) for f in scl],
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


class SaveSCLTrainer(Trainer):
    def __init__(
        self,
        *args,
        contrastive_loss_weight: float = 0.05,
        contrastive_margin: float = 0.5,
        contrastive_loss_type: str = "hinge",
        preference_beta: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.contrastive_loss_weight = contrastive_loss_weight
        self.contrastive_margin = contrastive_margin
        self.contrastive_loss_type = contrastive_loss_type
        self.preference_beta = preference_beta

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs_for_return = None
        total = torch.tensor(0.0, device=model.device)
        parts = []

        if inputs.get("sft_count", 0) > 0:
            sft_inputs = {
                "input_ids": inputs["sft_input_ids"],
                "attention_mask": inputs["sft_attention_mask"],
                "labels": inputs["sft_labels"],
            }
            out = model(**sft_inputs)
            outputs_for_return = out
            nll = per_example_nll(out.logits, inputs["sft_labels"])
            weights = inputs["sft_weights"].to(nll.device, dtype=nll.dtype)
            loss_sft = (nll * weights).sum() / weights.sum().clamp_min(1e-8)
            total = total + loss_sft
            parts.append(("loss_sft", loss_sft.detach()))

        if inputs.get("scl_count", 0) > 0 and self.contrastive_loss_weight > 0:
            pos_out = model(
                input_ids=inputs["pos_input_ids"],
                attention_mask=inputs["pos_attention_mask"],
                labels=inputs["pos_labels"],
            )
            neg_out = model(
                input_ids=inputs["neg_input_ids"],
                attention_mask=inputs["neg_attention_mask"],
                labels=inputs["neg_labels"],
            )
            if outputs_for_return is None:
                outputs_for_return = pos_out
            pos_nll = per_example_nll(pos_out.logits, inputs["pos_labels"])
            neg_nll = per_example_nll(neg_out.logits, inputs["neg_labels"])
            if self.contrastive_loss_type == "hinge":
                cl = F.relu(self.contrastive_margin + pos_nll - neg_nll)
            elif self.contrastive_loss_type == "preference":
                logp_chosen_minus_rejected = -pos_nll + neg_nll
                cl = -F.logsigmoid(self.preference_beta * logp_chosen_minus_rejected)
            else:
                raise ValueError(f"Unsupported contrastive_loss_type: {self.contrastive_loss_type}")
            weights = inputs["contrastive_weights"].to(cl.device, dtype=cl.dtype)
            frequency_scale = inputs["contrastive_frequency_scale"].to(cl.device, dtype=cl.dtype).mean()
            loss_cl = (cl * weights).sum() / weights.sum().clamp_min(1e-8)
            total = total + self.contrastive_loss_weight * frequency_scale * loss_cl
            parts.append(("loss_save_scl", loss_cl.detach()))

        if not parts:
            total = torch.tensor(0.0, device=model.device, requires_grad=True)

        return (total, outputs_for_return) if return_outputs else total


def load_model(args: argparse.Namespace):
    dtype = torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else None)
    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation

    if args.adapter_path:
        if PeftModel is None:
            raise ImportError("PEFT is required for --adapter_path")
        if not args.base_model_name:
            raise ValueError("--base_model_name is required when --adapter_path is used")
        tokenizer = AutoTokenizer.from_pretrained(
            args.base_model_name,
            use_fast=False,
            trust_remote_code=args.trust_remote_code,
        )
        base_model = AutoModelForCausalLM.from_pretrained(args.base_model_name, **load_kwargs)
        model = PeftModel.from_pretrained(base_model, args.adapter_path, is_trainable=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            use_fast=False,
            trust_remote_code=args.trust_remote_code,
        )
        model = AutoModelForCausalLM.from_pretrained(args.model_name, **load_kwargs)
        if args.use_lora:
            if get_peft_model is None or LoraConfig is None:
                raise ImportError("PEFT is required for --use_lora")
            target_modules = [item.strip() for item in args.lora_target_modules.split(",") if item.strip()]
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=target_modules,
            )
            model = get_peft_model(model, lora_config)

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


class LossLogCallback(transformers.TrainerCallback):
    def __init__(self, output_dir: str):
        self.path = Path(output_dir) / "loss_save_scl.jsonl"

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_local_process_zero or not logs:
            return
        payload = {"step": int(state.global_step)}
        for k, v in logs.items():
            try:
                payload[k] = float(v)
            except Exception:
                payload[k] = v
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def filter_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    params = set(inspect.signature(cls.__init__).parameters)
    if "eval_strategy" in kwargs and "eval_strategy" not in params and "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return {k: v for k, v in kwargs.items() if k in params and v is not None}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Pair-RE + Verified Evidence + SAVE-SCL.")
    parser.add_argument("--config", default=None)

    parser.add_argument("--model_name", default=None)
    parser.add_argument("--base_model_name", default=None)
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--train_path", default=None)
    parser.add_argument("--save_scl_path", default=None)
    parser.add_argument("--schema_path", default=None)
    parser.add_argument("--output_dir", default="artifacts/checkpoints/pair_re/stage2_pair_re_save_scl")

    parser.add_argument("--training_mode", default="gold_plus_evidence", choices=["gold_only", "gold_plus_evidence", "evidence_only"])
    parser.add_argument("--predict_loss_weight", type=float, default=1.0)
    parser.add_argument("--evidence_loss_weight", type=float, default=1.0)
    parser.add_argument("--ner_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_positive_loss_weight", type=float, default=1.0)
    parser.add_argument("--re_negative_loss_weight", type=float, default=0.5)
    parser.add_argument("--min_contrastive_weight", type=float, default=0.0)

    parser.add_argument("--contrastive_loss_weight", type=float, default=0.05)
    parser.add_argument("--contrastive_margin", type=float, default=0.5)
    parser.add_argument("--contrastive_loss_type", default="hinge", choices=["hinge", "preference"])
    parser.add_argument("--preference_beta", type=float, default=1.0)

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
    parser.add_argument("--val_path", default=None, help="Accepted for command compatibility; evaluation is not run here.")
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
    config = load_config(args.config)
    args = merge_args(args, config, parser)

    required = ("train_path", "save_scl_path", "schema_path")
    for field in required:
        if not getattr(args, field):
            raise ValueError(f"--{field} is required")
    if not args.adapter_path and not args.model_name:
        raise ValueError("Provide --adapter_path + --base_model_name or --model_name")

    configure_logging(args.output_dir, args.log_level)
    set_seed(args.seed)

    sft_examples, scl_examples, reports = load_sft_and_save_scl(
        train_path=args.train_path,
        save_scl_path=args.save_scl_path,
        schema_path=args.schema_path,
        training_mode=args.training_mode,
        re_positive_loss_weight=args.re_positive_loss_weight,
        re_negative_loss_weight=args.re_negative_loss_weight,
        min_contrastive_weight=args.min_contrastive_weight,
    )
    if args.contrastive_loss_weight <= 0:
        scl_examples = []
        reports["save_scl"]["loaded_contrastive_examples_used"] = 0
        reports["save_scl"]["disabled_reason"] = "contrastive_loss_weight <= 0"
    else:
        reports["save_scl"]["loaded_contrastive_examples_used"] = len(scl_examples)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir, "data_reports.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.contrastive_loss_weight > 0 and not scl_examples:
        raise ValueError(
            "contrastive_loss_weight > 0 but no usable SAVE-SCL contrastive examples were loaded. "
            "Regenerate student negatives with prompt_mode=negative, rebuild SAVE-SCL pairs, "
            "or set --contrastive_loss_weight 0 for the continue_no_cl control."
        )
    LOGGER.info("Loaded SFT=%d, SAVE-SCL=%d", len(sft_examples), len(scl_examples))

    model, tokenizer = load_model(args)
    dataset = SaveSCLDataset(sft_examples, scl_examples, tokenizer, args)
    collator = SaveSCLCollator(tokenizer)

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

    trainer = SaveSCLTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        contrastive_loss_weight=args.contrastive_loss_weight,
        contrastive_margin=args.contrastive_margin,
        contrastive_loss_type=args.contrastive_loss_type,
        preference_beta=args.preference_beta,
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
