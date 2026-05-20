import argparse
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Union, get_args, get_origin

import yaml


@dataclass
class Config:
    model_name: str = "/public/home/huzhiwei/Code/model_weights/flan_t5_base"
    max_input_length: int = 512
    max_output_length: int = 256

    mode: str = "step_by_step"
    alpha: float = 0.5
    beta: float = 0.2
    gamma: float = 0.3
    learning_rate: float = 3e-5
    batch_size: Optional[int] = None
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    num_epochs: int = 10
    eval_steps: int = 250
    save_steps: int = 250
    logging_steps: int = 20
    save_total_limit: int = 2
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    fp16: bool = False
    bf16: bool = False
    gradient_checkpointing: bool = True
    dataloader_num_workers: int = 4
    ddp_find_unused_parameters: bool = True
    seed: int = 42

    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str = "q,v"

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    deepseek_temperature: float = 0.8
    deepseek_max_tokens: int = 1024

    dataset_dir: str = "dataset"
    augmented_path: Optional[str] = None
    output_dir: str = "output"
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    max_test_samples: Optional[int] = None

    augment_batch_size: int = 10
    consistency_mode: str = "exact"
    resume_augment: bool = True

    pipeline_re: bool = False

    # 对比蒸馏参数 (QCRD-style Contrastive Rationale Distillation)
    contrastive_enabled: bool = False
    contrastive_lambda: float = 0.1
    contrastive_margin: float = 0.5
    contrastive_temperature: float = 1.5
    contrastive_sample_interval: int = 500

    # CODI 隐空间推理参数 (Continuous Chain-of-Thought via Self-Distillation)
    codi_enabled: bool = False
    codi_num_thoughts: int = 6
    codi_lambda: float = 0.5
    codi_teacher_weight: float = 0.5
    codi_student_weight: float = 1.0

    # SPRD 参数 (Schema-aware Purified Rationale Distillation)
    sprd_enabled: bool = False
    ner_alpha: float = 0.85  # NER prediction weight
    ner_beta: float = 0.10   # NER evidence weight
    ner_gamma: float = 0.05  # NER verification weight
    re_alpha: float = 0.60   # RE prediction weight
    re_beta: float = 0.20    # RE evidence weight
    re_gamma: float = 0.10   # RE verification weight

    # IE Schema (数据集特定，不同数据集的实体/关系类型可能不同)
    schema_entity_types: Optional[List[str]] = None   # 如 ["CROP", "VAR", "GENE", ...]
    schema_relation_types: Optional[List[str]] = None  # 如 ["CON", "USE", "HAS", ...]
    schema_relation_constraints: Optional[Dict[str, Dict[str, List[str]]]] = None
    schema_config_path: Optional[str] = None  # path to configs/schema.yaml
    # 格式: {"CON": {"head": ["VAR", "GENE"], "tail": ["CROP", "GENE"]}, ...}

    model_type: str = "auto"  # "auto", "seq2seq", or "causal"
    eval_strategy: str = "steps"

    FIELD_TYPES = {}

    CAUSAL_MODEL_KEYWORDS = [
        "qwen", "llama", "mistral", "internlm", "glm", "deepseek-r1",
        "gpt-oss", "phi", "gemma", "bloom", "falcon", "mpt",
    ]

    def __post_init__(self):
        self.FIELD_TYPES = {k: v for k, v in self.__annotations__.items()}
        self._coerce_types()
        if self.batch_size is not None:
            self.per_device_train_batch_size = self.batch_size
            self.per_device_eval_batch_size = self.batch_size
        if self.fp16 and self.bf16:
            raise ValueError("fp16 and bf16 cannot both be enabled")
        if self.model_type == "auto":
            self.model_type = self._detect_model_type()

    def _detect_model_type(self) -> str:
        name_lower = self.model_name.lower()
        for kw in self.CAUSAL_MODEL_KEYWORDS:
            if kw in name_lower:
                return "causal"
        return "seq2seq"

    def _coerce_types(self):
        for name, field_type in self.__annotations__.items():
            value = getattr(self, name)
            coerced = self._coerce_value(field_type, value)
            setattr(self, name, coerced)

    @staticmethod
    def _flatten_config(data):
        flat = {}
        special_keys = {
            ("model", "name"): "model_name",
            ("lora", "use_lora"): "use_lora",
            ("lora", "r"): "lora_r",
            ("lora", "alpha"): "lora_alpha",
            ("lora", "dropout"): "lora_dropout",
            ("lora", "target_modules"): "lora_target_modules",
            ("deepseek", "api_key"): "deepseek_api_key",
            ("deepseek", "base_url"): "deepseek_base_url",
            ("deepseek", "model"): "deepseek_model",
            ("deepseek", "temperature"): "deepseek_temperature",
            ("deepseek", "max_tokens"): "deepseek_max_tokens",
            ("data", "dataset_dir"): "dataset_dir",
            ("data", "augmented_path"): "augmented_path",
            ("data", "output_dir"): "output_dir",
            ("model", "type"): "model_type",
            ("training", "eval_strategy"): "eval_strategy",
            ("data", "max_train_samples"): "max_train_samples",
            ("data", "max_eval_samples"): "max_eval_samples",
            ("data", "max_test_samples"): "max_test_samples",
            ("augment", "batch_size"): "augment_batch_size",
            ("augment", "consistency_mode"): "consistency_mode",
            ("augment", "resume"): "resume_augment",
            ("contrastive", "enabled"): "contrastive_enabled",
            ("contrastive", "lambda"): "contrastive_lambda",
            ("contrastive", "margin"): "contrastive_margin",
            ("contrastive", "temperature"): "contrastive_temperature",
            ("contrastive", "sample_interval"): "contrastive_sample_interval",
            ("codi", "enabled"): "codi_enabled",
            ("codi", "num_thoughts"): "codi_num_thoughts",
            ("codi", "lambda"): "codi_lambda",
            ("codi", "teacher_weight"): "codi_teacher_weight",
            ("codi", "student_weight"): "codi_student_weight",
            ("sprd", "enabled"): "sprd_enabled",
            ("sprd", "ner_alpha"): "ner_alpha",
            ("sprd", "ner_beta"): "ner_beta",
            ("sprd", "ner_gamma"): "ner_gamma",
            ("sprd", "re_alpha"): "re_alpha",
            ("sprd", "re_beta"): "re_beta",
            ("sprd", "re_gamma"): "re_gamma",
            ("schema", "entity_types"): "schema_entity_types",
            ("schema", "relation_types"): "schema_relation_types",
            ("schema", "relation_constraints"): "schema_relation_constraints",
            ("schema", "config_path"): "schema_config_path",
        }
        for section_name, section_val in data.items():
            if isinstance(section_val, dict):
                for key, value in section_val.items():
                    flat[special_keys.get((section_name, key), key)] = value
            else:
                flat[section_name] = section_val
        return flat

    @staticmethod
    def _argument_type(field_type):
        origin = get_origin(field_type)
        args = [arg for arg in get_args(field_type) if arg is not type(None)]

        if field_type is bool:
            return lambda x: x.lower() == "true"
        if field_type in (str, int, float):
            return field_type
        if origin is Union and len(args) == 1:
            nested_type = args[0]
            if nested_type is bool:
                return lambda x: x.lower() == "true"
            if nested_type in (str, int, float):
                return nested_type
        return None

    @classmethod
    def _coerce_value(cls, field_type, value):
        if value is None:
            return None

        origin = get_origin(field_type)
        args = [arg for arg in get_args(field_type) if arg is not type(None)]
        target_type = field_type
        if origin is Union and len(args) == 1:
            target_type = args[0]

        if target_type is bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.lower() == "true"
            return bool(value)
        if target_type is int:
            return int(value)
        if target_type is float:
            return float(value)
        if target_type is str:
            return str(value)
        return value

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        flat = cls._flatten_config(data)
        return cls(**{k: v for k, v in flat.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_args(cls) -> "Config":
        parser = argparse.ArgumentParser()
        fields = cls.__dataclass_fields__
        for name, field_info in fields.items():
            arg_type = cls._argument_type(field_info.type)
            if arg_type is not None:
                parser.add_argument(f"--{name}", type=arg_type, default=None)
        parser.add_argument("--config", type=str, default=None)
        args = parser.parse_args()

        cfg = cls.from_yaml(args.config) if args.config else cls()

        for name in fields:
            value = getattr(args, name, None)
            if value is not None:
                setattr(cfg, name, value)

        if cfg.batch_size is not None:
            cfg.per_device_train_batch_size = cfg.batch_size
            cfg.per_device_eval_batch_size = cfg.batch_size

        env_key = os.environ.get("DEEPSEEK_API_KEY")
        if env_key and not cfg.deepseek_api_key:
            cfg.deepseek_api_key = env_key

        if cfg.fp16 and cfg.bf16:
            raise ValueError("fp16 and bf16 cannot both be enabled")

        return cfg
