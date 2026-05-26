"""Configuration utilities for SPRD training.

This module intentionally keeps configuration permissive:
- reads a YAML file passed by --config
- accepts flat or nested YAML sections
- accepts CLI overrides such as --learning_rate 1e-5 or --bf16 true
- preserves unknown keys as attributes so new experiments do not require code edits

Expected usage:
    cfg = Config.from_args()
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

try:
    import yaml
except Exception as exc:  # pragma: no cover
    raise ImportError("config.py requires PyYAML: pip install pyyaml") from exc


def _str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")


def _maybe_parse_scalar(value: Any) -> Any:
    """Parse CLI string values into bool/int/float/list/dict when possible."""
    if not isinstance(value, str):
        return value

    text = value.strip()
    low = text.lower()

    if low in {"none", "null"}:
        return None
    if low in {"true", "false", "yes", "no", "on", "off"}:
        return _str2bool(low)

    # Try Python literals first: lists, dicts, quoted strings, ints, floats.
    try:
        return ast.literal_eval(text)
    except Exception:
        pass

    # Fallback numeric parsing for unquoted values like 1e-5.
    try:
        if any(ch in text for ch in [".", "e", "E"]):
            return float(text)
        return int(text)
    except Exception:
        return value


def _expand_path(value: Any) -> Any:
    if isinstance(value, str) and ("/" in value or value.startswith("~") or "$" in value):
        return os.path.expandvars(os.path.expanduser(value))
    return value


def _deep_update(base: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _flatten_nested_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten common YAML section names into the top-level Config namespace.

    The project has used both flat configs and nested configs. This function
    supports both while keeping explicit top-level keys highest priority.
    """
    if not raw:
        return {}

    nested_sections = {
        "model",
        "data",
        "dataset",
        "training",
        "train",
        "optimization",
        "optimizer",
        "generation",
        "lora",
        "peft",
        "sprd",
        "contrastive",
        "codi",
        "deepspeed",
        "distributed",
        "schema",
        "eval",
        "evaluation",
        "logging",
    }

    flattened: Dict[str, Any] = {}

    for section in nested_sections:
        value = raw.get(section)
        if isinstance(value, dict):
            for k, v in value.items():
                # Section-specific aliases are handled below.
                flattened[k] = v

    # Top-level keys override nested keys.
    for k, v in raw.items():
        if k not in nested_sections:
            flattened[k] = v

    # Common aliases from nested sections / older configs.
    aliases = {
        "model": "model_name",
        "pretrained_model_name_or_path": "model_name",
        "base_model": "model_name",
        "dataset_path": "dataset_dir",
        "data_dir": "dataset_dir",
        "train_dir": "dataset_dir",
        "epochs": "num_epochs",
        "num_train_epochs": "num_epochs",
        "batch_size": "per_device_train_batch_size",
        "eval_batch_size": "per_device_eval_batch_size",
        "grad_accum_steps": "gradient_accumulation_steps",
        "max_input_len": "max_input_length",
        "max_output_len": "max_output_length",
        "lr": "learning_rate",
        "wd": "weight_decay",
        "evaluation_strategy": "eval_strategy",
        "schema_path": "schema_config_path",
        "schema_config": "schema_config_path",
        "schema_yaml": "schema_config_path",
        "enabled": "sprd_enabled",  # only meaningful if used in flat files; sprd.enabled is handled below
    }

    for old, new in list(aliases.items()):
        if old in flattened and new not in flattened:
            flattened[new] = flattened[old]

    # Handle nested booleans with ambiguous key names.
    if isinstance(raw.get("sprd"), dict):
        sprd = raw["sprd"]
        if "enabled" in sprd:
            flattened["sprd_enabled"] = sprd["enabled"]
        if "augmented_path" in sprd:
            flattened["augmented_path"] = sprd["augmented_path"]

    if isinstance(raw.get("lora"), dict):
        lora = raw["lora"]
        if "enabled" in lora:
            flattened["use_lora"] = lora["enabled"]
        if "target_modules" in lora:
            tm = lora["target_modules"]
            flattened["lora_target_modules"] = ",".join(tm) if isinstance(tm, list) else tm

    if isinstance(raw.get("deepspeed"), dict):
        ds = raw["deepspeed"]
        if "enabled" in ds:
            flattened["use_deepspeed"] = ds["enabled"]
        if "config" in ds:
            flattened["deepspeed_config"] = ds["config"]

    if isinstance(raw.get("schema"), dict):
        schema = raw["schema"]
        if "config_path" in schema:
            flattened["schema_config_path"] = schema["config_path"]
        if "path" in schema:
            flattened["schema_config_path"] = schema["path"]

    return flattened


def _parse_unknown_cli(unknown: Iterable[str]) -> Dict[str, Any]:
    """Parse unknown --key value CLI overrides without rejecting future fields."""
    result: Dict[str, Any] = {}
    tokens = list(unknown)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            i += 1
            continue

        key = token[2:].replace("-", "_")

        # Boolean flag form: --flag
        if i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
            result[key] = True
            i += 1
            continue

        result[key] = _maybe_parse_scalar(tokens[i + 1])
        i += 2

    return result


@dataclass
class Config:
    # ------------------------------------------------------------------
    # Basic
    # ------------------------------------------------------------------
    config: Optional[str] = None
    seed: int = 42
    output_dir: str = "outputs/sprd"
    mode: str = "combined"

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    model_type: str = "causal"  # causal | seq2seq
    low_cpu_mem_usage: bool = True
    attn_implementation: Optional[str] = None

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    dataset_dir: str = "dataset"
    augmented_path: Optional[str] = None
    pipeline_re: bool = True
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    max_test_samples: Optional[int] = None
    max_input_length: int = 1536
    max_output_length: int = 512
    max_verify_to_predict_ratio: Optional[float] = 1.0

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    num_epochs: float = 3.0
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"
    lr_scheduler_type: str = "cosine"

    fp16: bool = False
    bf16: bool = True
    tf32: bool = True
    gradient_checkpointing: bool = True
    torch_compile: bool = False

    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    dataloader_persistent_workers: bool = False

    eval_strategy: str = "steps"
    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 3
    logging_steps: int = 20
    report_to: str = "none"

    # ------------------------------------------------------------------
    # Multi-GPU / DeepSpeed / DDP
    # ------------------------------------------------------------------
    use_deepspeed: bool = True
    deepspeed_config: Optional[str] = "configs/ds_zero2_sprd.json"
    deepspeed: Optional[str] = None

    ddp_find_unused_parameters: bool = False
    ddp_broadcast_buffers: bool = False
    ddp_bucket_cap_mb: int = 25
    ddp_timeout: int = 1800
    save_on_each_node: bool = False

    # ------------------------------------------------------------------
    # LoRA / PEFT
    # ------------------------------------------------------------------
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    merge_lora_after_train: bool = False

    # ------------------------------------------------------------------
    # Legacy multitask weights
    # ------------------------------------------------------------------
    alpha: float = 0.6
    beta: float = 0.2
    gamma: float = 0.1

    # ------------------------------------------------------------------
    # SPRD
    # ------------------------------------------------------------------
    sprd_enabled: bool = True
    ner_alpha: float = 0.85
    ner_beta: float = 0.10
    ner_gamma: float = 0.05
    re_alpha: float = 0.60
    re_beta: float = 0.20
    re_gamma: float = 0.10

    schema_config_path: Optional[str] = "configs/schema.yaml"

    # ------------------------------------------------------------------
    # Contrastive / QCRD-style candidate contrastive
    # ------------------------------------------------------------------
    contrastive_enabled: bool = True
    contrastive_lambda: float = 0.15
    contrastive_margin: float = 0.5
    contrastive_temperature: float = 1.5
    contrastive_sample_interval: int = 500

    # ------------------------------------------------------------------
    # CODI legacy
    # ------------------------------------------------------------------
    codi_enabled: bool = False
    codi_num_thoughts: int = 6
    codi_lambda: float = 0.5
    codi_teacher_weight: float = 0.5
    codi_student_weight: float = 1.0

    # ------------------------------------------------------------------
    # Extra unknown config values are preserved here and as attributes.
    # ------------------------------------------------------------------
    extra: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_args(cls, argv: Optional[Iterable[str]] = None) -> "Config":
        parser = argparse.ArgumentParser(description="SPRD training configuration", allow_abbrev=False)
        parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")

        # Register known fields as optional overrides.
        for field_obj in dataclasses.fields(cls):
            name = field_obj.name
            if name in {"config", "extra"}:
                continue
            default = field_obj.default
            arg_name = f"--{name}"

            if isinstance(default, bool):
                parser.add_argument(arg_name, type=_str2bool, nargs="?", const=True, default=None)
            else:
                parser.add_argument(arg_name, type=str, default=None)

        known, unknown = parser.parse_known_args(argv)

        values: Dict[str, Any] = {}

        # 1. YAML
        if known.config:
            config_path = _expand_path(known.config)
            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Config file not found: {config_path}")
            with open(config_path, "r", encoding="utf-8") as f:
                raw_yaml = yaml.safe_load(f) or {}
            if not isinstance(raw_yaml, dict):
                raise ValueError(f"YAML config must be a mapping, got {type(raw_yaml)}")
            values.update(_flatten_nested_config(raw_yaml))
            values["config"] = config_path

        # 2. Known CLI overrides
        for field_obj in dataclasses.fields(cls):
            name = field_obj.name
            if name in {"extra"}:
                continue
            cli_value = getattr(known, name, None)
            if cli_value is not None:
                values[name] = _maybe_parse_scalar(cli_value)

        # 3. Unknown CLI overrides
        values.update(_parse_unknown_cli(unknown))

        # 4. Normalize selected values
        if values.get("deepspeed") and not values.get("deepspeed_config"):
            values["deepspeed_config"] = values["deepspeed"]

        if isinstance(values.get("lora_target_modules"), list):
            values["lora_target_modules"] = ",".join(values["lora_target_modules"])

        # Keep only declared dataclass fields for construction.
        field_names = {f.name for f in dataclasses.fields(cls)}
        init_values = {}
        extra = {}
        for key, value in values.items():
            value = _expand_path(value)
            if key in field_names:
                init_values[key] = value
            else:
                extra[key] = value

        cfg = cls(**init_values)
        cfg.extra.update(extra)

        # Expose unknowns as attributes for permissive future use.
        for key, value in extra.items():
            setattr(cfg, key, value)

        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.model_type not in {"causal", "seq2seq"}:
            raise ValueError(f"model_type must be 'causal' or 'seq2seq', got {self.model_type!r}")

        if self.mode not in {"step_by_step", "revthink", "combined"}:
            raise ValueError(f"mode must be step_by_step, revthink, or combined, got {self.mode!r}")

        if self.fp16 and self.bf16:
            raise ValueError("fp16 and bf16 cannot both be true")

        if self.per_device_train_batch_size < 1:
            raise ValueError("per_device_train_batch_size must be >= 1")

        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")

        if self.max_input_length < 1 or self.max_output_length < 1:
            raise ValueError("max_input_length and max_output_length must be positive")

        # If DeepSpeed is explicitly disabled, clear the path so train.py does not load it.
        if not self.use_deepspeed:
            self.deepspeed_config = None

    @property
    def global_train_batch_size(self) -> int:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        return self.per_device_train_batch_size * self.gradient_accumulation_steps * world_size

    def to_dict(self) -> Dict[str, Any]:
        data = dataclasses.asdict(self)
        data.update(self.extra)
        return data

    def __repr__(self) -> str:
        items = self.to_dict()
        # Keep logs readable while still showing important paths.
        keys = [
            "config", "model_name", "model_type", "dataset_dir", "augmented_path",
            "output_dir", "sprd_enabled", "use_lora", "use_deepspeed",
            "deepspeed_config", "bf16", "fp16", "gradient_checkpointing",
            "per_device_train_batch_size", "gradient_accumulation_steps",
            "global_train_batch_size", "learning_rate", "num_epochs",
        ]
        visible = {k: (self.global_train_batch_size if k == "global_train_batch_size" else items.get(k)) for k in keys}
        return f"Config({visible})"
