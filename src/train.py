import os
import re
import json
import inspect
import logging
from typing import Dict, Optional, Iterable, List

import torch
import torch.distributed as dist
import transformers
from transformers import (
    AutoConfig, AutoModelForSeq2SeqLM, AutoModelForCausalLM,
    AutoTokenizer, Seq2SeqTrainingArguments, TrainingArguments, set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType

from config import Config
from data_loader import (
    load_dataset,
    load_augmented,
    linearize_sample,
    linearize_entities,
    linearize_relations,
    filter_entities_to_restricted_schema,
    filter_relations_to_restricted_schema,
)
from model_utils import UIEDataCollator, UIETrainer, CausalLMDataCollator, CausalLMTrainer, ContrastiveTrainer, CODITrainer, SPRDTrainer
from metrics import build_compute_metrics, parse_model_output
from schema import load_schema, is_locatable, DEFAULT_ENTITY_TYPES, DEFAULT_RELATION_TYPES
from utils import setup_logging

logger = logging.getLogger(__name__)


def get_active_entity_types(schema: Optional[Dict[str, object]] = None) -> List[str]:
    values = (schema or {}).get("entity_types") if schema else None
    labels = values or DEFAULT_ENTITY_TYPES
    return sorted(str(v).strip().upper() for v in labels if str(v).strip())


def get_active_relation_types(schema: Optional[Dict[str, object]] = None) -> List[str]:
    values = (schema or {}).get("relation_types") if schema else None
    labels = values or DEFAULT_RELATION_TYPES
    return sorted(str(v).strip().upper() for v in labels if str(v).strip())


def build_entity_prompt_block(schema: Optional[Dict[str, object]] = None) -> str:
    entity_types = get_active_entity_types(schema)
    lines = [
        f"Use only these entity labels: {', '.join(entity_types)}.",
        "Copy each entity text exactly from the input text.",
        "Only output spans that literally appear in the input text.",
        "Do not output schema descriptions, label explanations, generic category names, or examples.",
        "List each entity at most once.",
        "Format: [E] entity_text [T] entity_type",
        "Do not output labels outside this schema.",
    ]
    return "\n".join(lines)


def build_relation_prompt_block(schema: Optional[Dict[str, object]] = None) -> str:
    relation_types = get_active_relation_types(schema)
    lines = [
        f"Use only these relation labels: {', '.join(relation_types)}.",
        "Do not output relation descriptions, schema notes, or examples.",
    ]
    return "\n".join(lines)


class LossLogCallback(transformers.trainer_callback.TrainerCallback):
    """Write training logs as JSONL for reliable monitoring.

    Example:
        tail -f outputs/xxx/loss.log
    """

    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    @staticmethod
    def _to_jsonable(value):
        try:
            if value is None:
                return None
            if hasattr(value, "item"):
                value = value.item()
            return float(value)
        except Exception:
            return value

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or not state.is_local_process_zero:
            return
        payload = {"step": int(state.global_step)}
        for k, v in sorted(logs.items()):
            payload[k] = self._to_jsonable(v)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()


def _normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip().lower())


def filter_re_candidate_entities(entities, text: str):
    return filter_entities_to_restricted_schema(entities or [], text=text)


def _is_supported_entity(item: Dict) -> bool:
    label = str(item.get("label", "")).strip().upper()
    return bool(item.get("text")) and label in set(get_active_entity_types())


def _is_supported_relation(item: Dict) -> bool:
    head_type = str(item.get("head_type", "")).strip().upper()
    rel = str(item.get("label", "")).strip().upper()
    tail_type = str(item.get("tail_type", "")).strip().upper()
    entity_types = set(get_active_entity_types())
    relation_types = set(get_active_relation_types())
    return (
        bool(item.get("head"))
        and bool(item.get("tail"))
        and head_type in entity_types
        and tail_type in entity_types
        and rel in relation_types
    )


def _has_supported_verify_candidate(verify_input: str) -> bool:
    candidate = str(verify_input or "")
    if "[CANDIDATE]" in candidate:
        candidate = candidate.split("[CANDIDATE]", 1)[1].strip()
    relations = parse_model_output(candidate, "re")
    if relations:
        return all(_is_supported_relation(r) for r in relations)
    entities = parse_model_output(candidate, "ner")
    if entities:
        return all(_is_supported_entity(e) for e in entities)
    return False


def _filter_verify_examples_restricted(verify_examples):
    filtered = []
    for vex in verify_examples or []:
        verify_input = vex.get("verify_input", "")
        verify_target = vex.get("verify_target", "")
        if not verify_input or not verify_target:
            continue
        if not _has_supported_verify_candidate(verify_input):
            continue
        filtered.append(vex)
    return filtered


def build_restricted_target(sample: Dict, task_type: str, pipeline_re: bool = False) -> str:
    text = sample.get("text", "")
    if task_type == "ner":
        entities = filter_entities_to_restricted_schema(sample.get("entities", []), text=text)
        return linearize_entities(entities)
    if task_type == "re":
        entities = filter_entities_to_restricted_schema(sample.get("entities", []), text=text)
        relations = filter_relations_to_restricted_schema(sample.get("relations", []), entities=entities)
        return linearize_relations(relations)
    return linearize_sample(sample, pipeline=pipeline_re)


def select_train_subset(rows, limit: Optional[int], seed: int):
    if limit is None or len(rows) <= limit:
        return rows

    import random

    rng = random.Random(seed)
    ner_rows = []
    re_nonempty_rows = []
    re_empty_rows = []

    for row in rows:
        if str(row.get("task_type", "")).strip().lower() == "re":
            if str(row.get("linearized", "")).strip():
                re_nonempty_rows.append(row)
            else:
                re_empty_rows.append(row)
        else:
            ner_rows.append(row)

    for bucket in (ner_rows, re_nonempty_rows, re_empty_rows):
        rng.shuffle(bucket)

    selected = []
    remaining = limit

    take_re_nonempty = min(len(re_nonempty_rows), max(1, limit // 4), remaining) if re_nonempty_rows else 0
    selected.extend(re_nonempty_rows[:take_re_nonempty])
    remaining -= take_re_nonempty

    take_ner = min(len(ner_rows), max(1, limit // 4), remaining) if ner_rows else 0
    selected.extend(ner_rows[:take_ner])
    remaining -= take_ner

    take_re_empty = min(len(re_empty_rows), max(1, limit // 8), remaining) if re_empty_rows else 0
    selected.extend(re_empty_rows[:take_re_empty])
    remaining -= take_re_empty

    if remaining > 0:
        pool = (
            re_nonempty_rows[take_re_nonempty:]
            + ner_rows[take_ner:]
            + re_empty_rows[take_re_empty:]
        )
        selected.extend(pool[:remaining])

    rng.shuffle(selected)

    selected_re_nonempty = sum(
        1 for row in selected
        if str(row.get("task_type", "")).strip().lower() == "re" and str(row.get("linearized", "")).strip()
    )
    selected_re_empty = sum(
        1 for row in selected
        if str(row.get("task_type", "")).strip().lower() == "re" and not str(row.get("linearized", "")).strip()
    )
    selected_ner = len(selected) - selected_re_nonempty - selected_re_empty
    logger.info(
        "Selected train subset: total=%d ner=%d re_nonempty=%d re_empty=%d (from full ner=%d re_nonempty=%d re_empty=%d)",
        len(selected),
        selected_ner,
        selected_re_nonempty,
        selected_re_empty,
        len(ner_rows),
        len(re_nonempty_rows),
        len(re_empty_rows),
    )
    return selected


def get_env_rank() -> int:
    """Rank from torchrun/accelerate environment before process group is initialized."""
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))


def get_env_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "-1"))


def get_env_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main_process() -> bool:
    """Works both before and after torch.distributed initialization."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return get_env_rank() == 0


def cleanup_distributed() -> None:
    """Let Trainer/Accelerate manage distributed init; clean up only at process end."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def cfg_get(cfg, name: str, default=None):
    """Read config values safely so older Config classes keep working."""
    return getattr(cfg, name, default)


def _normalize_eval_strategy(value):
    if value is None:
        return "no"
    if value is False:
        return "no"
    text = str(value).strip().lower()
    if text in {"false", "none", "no", "off"}:
        return "no"
    if text in {"steps", "step"}:
        return "steps"
    if text in {"epoch", "epochs"}:
        return "epoch"
    return text


def configure_process_for_distributed() -> Dict[str, int]:
    """Set the CUDA device for torchrun-created local ranks.

    This avoids multiple ranks trying to allocate on cuda:0 during model construction.
    """
    local_rank = get_env_local_rank()
    world_size = get_env_world_size()
    rank = get_env_rank()

    if torch.cuda.is_available() and local_rank >= 0:
        torch.cuda.set_device(local_rank)

    return {"rank": rank, "local_rank": local_rank, "world_size": world_size}


def maybe_enable_tf32(cfg) -> None:
    """Enable TF32 matmul on Ampere+ GPUs when requested."""
    if not torch.cuda.is_available():
        return
    if bool(cfg_get(cfg, "tf32", True)):
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def resolve_torch_dtype(cfg):
    """Resolve dtype used for loading CausalLM weights."""
    if bool(cfg_get(cfg, "bf16", False)) and torch.cuda.is_available():
        return torch.bfloat16
    if bool(cfg_get(cfg, "fp16", False)) and torch.cuda.is_available():
        return torch.float16
    return None


def resolve_deepspeed_config(cfg) -> Optional[str]:
    """Resolve DeepSpeed config path.

    Priority:
      1. cfg.deepspeed_config / cfg.deepspeed
      2. SPRD default configs/ds_zero2_sprd.json
      3. legacy configs/ds_zero2.json
      4. None
    """
    explicit = cfg_get(cfg, "deepspeed_config", None) or cfg_get(cfg, "deepspeed", None)
    if explicit:
        return explicit

    if not bool(cfg_get(cfg, "use_deepspeed", True)):
        return None

    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    candidates = [
        os.path.join(root, "configs", "ds_zero2_sprd.json"),
        os.path.join(root, "configs", "ds_zero2.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def filter_training_args_kwargs(cls, kwargs: Dict) -> Dict:
    """Filter TrainingArguments kwargs by installed transformers version.

    This keeps the script compatible with versions using either eval_strategy or
    evaluation_strategy, and avoids crashes on newer optional DDP args.
    """
    params = set(inspect.signature(cls.__init__).parameters.keys())
    kwargs = dict(kwargs)

    if "eval_strategy" in kwargs and "eval_strategy" not in params and "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")

    return {k: v for k, v in kwargs.items() if k in params and v is not None}


def unwrap_model_for_save(trainer):
    """Unwrap DDP/DeepSpeed/PEFT wrappers for saving."""
    model = trainer.model
    if hasattr(trainer, "accelerator"):
        try:
            model = trainer.accelerator.unwrap_model(model)
        except Exception:
            pass
    while hasattr(model, "module"):
        model = model.module
    return model


def get_token_prefix(mode: str, task_type: str) -> Dict[str, str]:
    """Return input/output prefixes for different modes and task types."""
    prefixes = {
        "step_by_step": {
            "predict": f"predict_{task_type}: ",
            "explain": f"explain_{task_type}: ",
        },
        "revthink": {
            "forward": f"forward_{task_type}: ",
            "backward_text": f"backward_text_{task_type}: ",
            "backward": f"backward_{task_type}: ",
        },
        "combined": {
            "predict": f"predict_{task_type}: ",
            "explain": f"explain_{task_type}: ",
            "forward": f"forward_{task_type}: ",
            "backward": f"backward_{task_type}: ",
        },
    }
    return prefixes[mode]


def format_ner_predict_prompt(text: str, schema: Optional[Dict[str, object]] = None) -> str:
    entity_block = build_entity_prompt_block(schema)
    return (
        f"predict_ner: {text}\n"
        "Output only entities.\n"
        f"{entity_block}\n"
        "Output:"
    )



def format_re_predict_prompt(text: str, entities, schema: Optional[Dict[str, object]] = None) -> str:
    entity_block = linearize_entities(entities or []) or "None"
    relation_block = build_relation_prompt_block(schema)
    return (
        f"predict_re: {text}\n"
        f"Candidates: {entity_block}\n"
        "Output only relation triples in this format: [H] head_text [T] head_type [R] relation_type [O] tail_text [T] tail_type\n"
        "Use only candidate text and candidate type exactly as written in Candidates.\n"
        f"{relation_block}\n"
        "Head and tail must match a plausible relation from the text, not just co-occur.\n"
        "If no valid relation exists, output nothing.\n"
        "Do not output explanations or any other tags.\n"
        "Output:"
    )


class ProgressLogCallback(transformers.trainer_callback.TrainerCallback):
    def __init__(self):
        self._last_logged_step = -1

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_local_process_zero or not logs:
            return
        total_steps = int(state.max_steps or 0)
        step = int(state.global_step or 0)
        if total_steps <= 0 or step <= 0 or step == self._last_logged_step:
            return
        self._last_logged_step = step
        pct = 100.0 * step / max(total_steps, 1)
        logger.info(f"Training progress: {step}/{total_steps} ({pct:.1f}%)")


def _fill_none(values, fallback):
    """Replace None or empty values in a list with corresponding fallback values."""
    if values is None:
        return fallback
    return [v if v else f for v, f in zip(values, fallback)]



def _batched_get(examples, key, n, default=None):
    values = examples.get(key)
    if values is None:
        return [default] * n
    return values


def _has_text(value) -> bool:
    return bool(str(value or "").strip())


def _is_verify_batch(task_types, examples, n):
    hard_flags = _batched_get(examples, "is_hard_negative", n, False)
    verify_flags = _batched_get(examples, "is_verify_sample", n, False)
    verify_inputs = _batched_get(examples, "verify_input", n, "")
    verify_targets = _batched_get(examples, "verify_target", n, "")
    result = []
    for t, hn, vf, vin, vtgt in zip(task_types, hard_flags, verify_flags, verify_inputs, verify_targets):
        t = str(t or "").strip().lower()
        result.append(
            t.startswith("verify_")
            or bool(hn)
            or bool(vf)
            or _has_text(vin)
            or _has_text(vtgt)
        )
    return result


def _mask_labels_for_indices(label_ids, mask_flags):
    for i, flag in enumerate(mask_flags):
        if flag and i < len(label_ids):
            label_ids[i] = [-100] * len(label_ids[i])
    return label_ids


def tokenize_step_by_step(examples, tokenizer, max_input_len, max_output_len):
    """Tokenize for step-by-step mode: predict + explain tasks."""
    inputs = examples["text"]
    linearized = [x if x is not None else "" for x in examples["linearized"]]
    task_types = examples["task_type"]
    is_verify = _is_verify_batch(task_types, examples, len(inputs))

    predict_inputs = ["" if iv else f"predict_{t}: {inp}" for inp, t, iv in zip(inputs, task_types, is_verify)]
    model_inputs = tokenizer(predict_inputs, max_length=max_input_len, truncation=True, padding=False)

    explain_inputs = ["" if iv else f"explain_{t}: {inp}" for inp, t, iv in zip(inputs, task_types, is_verify)]
    expl_inputs = tokenizer(explain_inputs, max_length=max_input_len, truncation=True, padding=False)
    model_inputs["expl_input_ids"] = expl_inputs["input_ids"]
    model_inputs["expl_attention_mask"] = expl_inputs["attention_mask"]

    labels = tokenizer(["" if iv else lin for lin, iv in zip(linearized, is_verify)], max_length=max_output_len, truncation=True, padding=False)
    labels["input_ids"] = _mask_labels_for_indices(labels["input_ids"], is_verify)
    model_inputs["labels"] = labels["input_ids"]

    rationales = _fill_none(examples.get("forward_reasoning"), linearized)
    rationales = ["" if iv else r for r, iv in zip(rationales, is_verify)]
    aux_labels = tokenizer(rationales, max_length=max_output_len, truncation=True, padding=False)
    aux_labels["input_ids"] = _mask_labels_for_indices(aux_labels["input_ids"], is_verify)
    model_inputs["aux_labels"] = aux_labels["input_ids"]

    model_inputs["task_type"] = task_types
    return model_inputs


def tokenize_revthink(examples, tokenizer, max_input_len, max_output_len):
    """Tokenize for revthink mode: forward + backward_text + backward tasks."""
    inputs = examples["text"]
    linearized = [x if x is not None else "" for x in examples["linearized"]]
    task_types = examples["task_type"]
    is_verify = _is_verify_batch(task_types, examples, len(inputs))

    forward_inputs = ["" if iv else f"forward_{t}: {inp}" for inp, t, iv in zip(inputs, task_types, is_verify)]
    model_inputs = tokenizer(forward_inputs, max_length=max_input_len, truncation=True, padding=False)

    forward_reasoning = _fill_none(examples.get("forward_reasoning"), linearized)
    forward_reasoning = ["" if iv else fr for fr, iv in zip(forward_reasoning, is_verify)]
    fr_labels = tokenizer(forward_reasoning, max_length=max_output_len, truncation=True, padding=False)
    fr_labels["input_ids"] = _mask_labels_for_indices(fr_labels["input_ids"], is_verify)
    model_inputs["labels"] = fr_labels["input_ids"]

    backward_texts = _fill_none(examples.get("verification_reasoning", examples.get("backward_text")), [""] * len(inputs))
    bq_inputs = [f"backward_text_{t}: {lin}" if bt and not iv else "" for lin, bt, t, iv in zip(linearized, backward_texts, task_types, is_verify)]
    bq_enc = tokenizer(bq_inputs, max_length=max_input_len, truncation=True, padding=False)
    model_inputs["bq_input_ids"] = bq_enc["input_ids"]
    model_inputs["bq_attention_mask"] = bq_enc["attention_mask"]
    bq_texts = ["" if iv else bt for bt, iv in zip(backward_texts, is_verify)]
    bq_labels = tokenizer(bq_texts, max_length=max_output_len, truncation=True, padding=False)
    bq_labels["input_ids"] = _mask_labels_for_indices(bq_labels["input_ids"], is_verify)
    model_inputs["bq_labels"] = bq_labels["input_ids"]

    backward_preds = _fill_none(examples.get("verification_pred", examples.get("backward_pred")), [""] * len(inputs))
    br_inputs = [f"backward_{t}: {bt}" if bt and not iv else "" for bt, t, iv in zip(backward_texts, task_types, is_verify)]
    br_enc = tokenizer(br_inputs, max_length=max_input_len, truncation=True, padding=False)
    model_inputs["br_input_ids"] = br_enc["input_ids"]
    model_inputs["br_attention_mask"] = br_enc["attention_mask"]
    br_labels = tokenizer(backward_preds, max_length=max_output_len, truncation=True, padding=False)
    br_mask = [iv or not _has_text(bp) for iv, bp in zip(is_verify, backward_preds)]
    br_labels["input_ids"] = _mask_labels_for_indices(br_labels["input_ids"], br_mask)
    model_inputs["br_labels"] = br_labels["input_ids"]

    model_inputs["task_type"] = task_types
    return model_inputs


def tokenize_combined(examples, tokenizer, max_input_len, max_output_len, pipeline_re=False):
    """Tokenize for combined mode: predict + explain + forward + backward tasks.

    Args:
        pipeline_re: If True, RE task uses pipeline mode (entities in input, only relations in output).
    """
    inputs = examples["text"]
    linearized = [x if x is not None else "" for x in examples["linearized"]]
    task_types = examples["task_type"]
    all_entities = examples.get("entities", [None] * len(inputs))
    all_relations = examples.get("relations", [None] * len(inputs))

    # Separate verify samples from standard samples.
    # Robust detection also catches hard negatives and explicit verify_input/verify_target records.
    is_verify = _is_verify_batch(task_types, examples, len(inputs))

    # Predict task - for RE in pipeline mode, include gold entities in input
    # Skip verify samples (they should not have predict loss)
    if pipeline_re:
        predict_inputs = []
        pipeline_labels = []
        for inp, t, ents, rels, lin, iv in zip(inputs, task_types, all_entities, all_relations, linearized, is_verify):
            if iv:
                # Verify samples: empty predict (no predict loss)
                predict_inputs.append("")
                pipeline_labels.append("")
            elif t == "re" and ents:
                filtered_ents = filter_re_candidate_entities(ents, inp)
                predict_inputs.append(format_re_predict_prompt(inp, filtered_ents))
                pipeline_labels.append(lin)
            else:
                if t == "ner":
                    predict_inputs.append(format_ner_predict_prompt(inp))
                else:
                    predict_inputs.append(f"predict_{t}: {inp}")
                pipeline_labels.append(lin)
        model_inputs = tokenizer(predict_inputs, max_length=max_input_len, truncation=True, padding=False)
        labels = tokenizer(pipeline_labels, max_length=max_output_len, truncation=True, padding=False)
    else:
        predict_inputs = ["" if iv else f"predict_{t}: {inp}" for inp, t, iv in zip(inputs, task_types, is_verify)]
        pipeline_labels = ["" if iv else lin for lin, iv in zip(linearized, is_verify)]
        model_inputs = tokenizer(predict_inputs, max_length=max_input_len, truncation=True, padding=False)
        labels = tokenizer(pipeline_labels, max_length=max_output_len, truncation=True, padding=False)

    # Mask labels for verify samples (set to -100 so they don't contribute to predict loss)
    for i in range(len(labels["input_ids"])):
        if is_verify[i]:
            labels["input_ids"][i] = [-100] * len(labels["input_ids"][i])
    model_inputs["labels"] = labels["input_ids"]

    # Explain task - skip verify samples
    explain_inputs = ["" if iv else f"explain_{t}: {inp}" for inp, t, iv in zip(inputs, task_types, is_verify)]
    expl_enc = tokenizer(explain_inputs, max_length=max_input_len, truncation=True, padding=False)
    model_inputs["expl_input_ids"] = expl_enc["input_ids"]
    model_inputs["expl_attention_mask"] = expl_enc["attention_mask"]
    rationales = _fill_none(examples.get("forward_reasoning"), linearized)
    rationales = ["" if iv else r for r, iv in zip(rationales, is_verify)]
    aux_labels = tokenizer(rationales, max_length=max_output_len, truncation=True, padding=False)
    aux_labels["input_ids"] = _mask_labels_for_indices(aux_labels["input_ids"], is_verify)
    model_inputs["aux_labels"] = aux_labels["input_ids"]

    # Forward reasoning task - skip verify samples
    forward_reasoning = _fill_none(examples.get("forward_reasoning"), linearized)
    forward_reasoning = ["" if iv else fr for fr, iv in zip(forward_reasoning, is_verify)]
    fr_inputs = ["" if iv else f"forward_{t}: {inp}" for inp, t, iv in zip(inputs, task_types, is_verify)]
    fr_enc = tokenizer(fr_inputs, max_length=max_input_len, truncation=True, padding=False)
    model_inputs["fr_input_ids"] = fr_enc["input_ids"]
    model_inputs["fr_attention_mask"] = fr_enc["attention_mask"]
    fr_labels = tokenizer(forward_reasoning, max_length=max_output_len, truncation=True, padding=False)
    fr_labels["input_ids"] = _mask_labels_for_indices(fr_labels["input_ids"], is_verify)
    model_inputs["fr_labels"] = fr_labels["input_ids"]

    # Backward reasoning task
    backward_texts = _fill_none(examples.get("verification_reasoning", examples.get("backward_text")), [""] * len(inputs))
    backward_preds = _fill_none(examples.get("verification_pred", examples.get("backward_pred")), [""] * len(inputs))
    br_inputs = [f"backward_{t}: {bt}" if bt else "" for bt, t in zip(backward_texts, task_types)]
    br_enc = tokenizer(br_inputs, max_length=max_input_len, truncation=True, padding=False)
    model_inputs["br_input_ids"] = br_enc["input_ids"]
    model_inputs["br_attention_mask"] = br_enc["attention_mask"]
    br_labels = tokenizer(backward_preds, max_length=max_output_len, truncation=True, padding=False)
    br_mask = [iv or not _has_text(bp) for iv, bp in zip(is_verify, backward_preds)]
    br_labels["input_ids"] = _mask_labels_for_indices(br_labels["input_ids"], br_mask)
    model_inputs["br_labels"] = br_labels["input_ids"]

    # Verify task (Module B): verify_input → verify_target
    # For verify_* samples, this is the primary task
    verify_inputs_raw = _batched_get(examples, "verify_input", len(inputs), "")
    verify_targets_raw = _batched_get(examples, "verify_target", len(inputs), "")
    has_verify = [_has_text(vi) and _has_text(vt) for vi, vt in zip(verify_inputs_raw, verify_targets_raw)]
    vr_texts = [f"{t}: {vi}" if hv else "" for t, vi, hv in zip(task_types, verify_inputs_raw, has_verify)]
    vr_enc = tokenizer(vr_texts, max_length=max_input_len, truncation=True, padding=False)
    vr_labels_enc = tokenizer(verify_targets_raw, max_length=max_output_len, truncation=True, padding=False)
    # Mask labels for samples without verify data
    for i in range(len(vr_labels_enc["input_ids"])):
        if not has_verify[i]:
            vr_labels_enc["input_ids"][i] = [-100] * len(vr_labels_enc["input_ids"][i])
    model_inputs["vr_input_ids"] = vr_enc["input_ids"]
    model_inputs["vr_attention_mask"] = vr_enc["attention_mask"]
    model_inputs["vr_labels"] = vr_labels_enc["input_ids"]

    model_inputs["task_type"] = task_types
    return model_inputs


def get_tokenize_fn(mode: str):
    fns = {
        "step_by_step": tokenize_step_by_step,
        "revthink": tokenize_revthink,
        "combined": tokenize_combined,
    }
    return fns[mode]


def _causal_tokenize_pair(tokenizer, inputs, outputs, max_input_len, max_output_len):
    """Tokenize input-output pairs for CausalLM with proper label masking.

    For each sample: concatenate [input_ids + output_ids + eos], mask input part in labels with -100.
    Returns dict with input_ids, attention_mask, labels.
    """
    inputs = [str(x) if x is not None else "" for x in inputs]
    outputs = [str(x) if x is not None else "" for x in outputs]

    input_enc = tokenizer(inputs, max_length=max_input_len, truncation=True, padding=False, add_special_tokens=False)
    output_enc = tokenizer(outputs, max_length=max_output_len, truncation=True, padding=False, add_special_tokens=False)

    all_input_ids = []
    all_attention_mask = []
    all_labels = []

    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        eos_token_id = tokenizer.pad_token_id

    for i in range(len(inputs)):
        inp_ids = input_enc["input_ids"][i]
        out_ids = output_enc["input_ids"][i]

        if eos_token_id is not None and (not out_ids or out_ids[-1] != eos_token_id):
            out_ids = out_ids + [eos_token_id]

        input_len = len(inp_ids)
        combined_ids = inp_ids + out_ids
        labels = [-100] * input_len + out_ids

        all_input_ids.append(combined_ids)
        all_attention_mask.append([1] * len(combined_ids))
        all_labels.append(labels)

    return {
        "input_ids": all_input_ids,
        "attention_mask": all_attention_mask,
        "labels": all_labels,
    }


def _apply_chat_template(tokenizer, texts, has_chat_template=True):
    """Apply chat template if available, otherwise return plain text."""
    if not has_chat_template:
        return texts
    results = []
    for text in texts:
        messages = [{"role": "user", "content": text}]
        try:
            formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            results.append(formatted)
        except Exception:
            results.append(text)
    return results


def tokenize_causal_combined(examples, tokenizer, max_input_len, max_output_len, pipeline_re=False, has_chat_template=True, codi_enabled=False, codi_num_thoughts=6):
    """Tokenize for CausalLM combined mode: predict + explain + forward + verify tasks."""
    inputs = examples["text"]
    linearized = [x if x is not None else "" for x in examples["linearized"]]
    task_types = examples["task_type"]
    all_entities = examples.get("entities", [None] * len(inputs))
    all_relations = examples.get("relations", [None] * len(inputs))

    # Separate verify samples from standard samples.
    # Robust detection also catches hard negatives and explicit verify_input/verify_target records.
    is_verify = _is_verify_batch(task_types, examples, len(inputs))

    # Predict task — skip verify samples
    if pipeline_re:
        predict_texts = []
        pipeline_labels = []
        for inp, t, ents, rels, lin, iv in zip(inputs, task_types, all_entities, all_relations, linearized, is_verify):
            if iv:
                predict_texts.append("")
                pipeline_labels.append("")
            elif t == "re" and ents:
                filtered_ents = filter_re_candidate_entities(ents, inp)
                predict_texts.append(format_re_predict_prompt(inp, filtered_ents))
                pipeline_labels.append(lin)
            else:
                if t == "ner":
                    predict_texts.append(format_ner_predict_prompt(inp))
                else:
                    predict_texts.append(f"predict_{t}: {inp}")
                pipeline_labels.append(lin)
    else:
        predict_texts = ["" if iv else f"predict_{t}: {inp}" for inp, t, iv in zip(inputs, task_types, is_verify)]
        pipeline_labels = ["" if iv else lin for lin, iv in zip(linearized, is_verify)]

    predict_texts = _apply_chat_template(tokenizer, predict_texts, has_chat_template)
    pred_enc = _causal_tokenize_pair(tokenizer, predict_texts, pipeline_labels, max_input_len, max_output_len)
    # Mask labels for verify samples
    for i in range(len(pred_enc["labels"])):
        if is_verify[i]:
            pred_enc["labels"][i] = [-100] * len(pred_enc["labels"][i])

    model_inputs = {
        "input_ids": pred_enc["input_ids"],
        "attention_mask": pred_enc["attention_mask"],
        "labels": pred_enc["labels"],
    }

    # Explain task — skip verify samples
    explain_texts = ["" if iv else f"explain_{t}: {inp}" for inp, t, iv in zip(inputs, task_types, is_verify)]
    explain_texts = _apply_chat_template(tokenizer, explain_texts, has_chat_template)
    rationales = _fill_none(examples.get("forward_reasoning"), linearized)
    rationales = ["" if iv else r for r, iv in zip(rationales, is_verify)]
    expl_enc = _causal_tokenize_pair(tokenizer, explain_texts, rationales, max_input_len, max_output_len)
    for i in range(len(expl_enc["labels"])):
        if is_verify[i]:
            expl_enc["labels"][i] = [-100] * len(expl_enc["labels"][i])
    model_inputs["expl_input_ids"] = expl_enc["input_ids"]
    model_inputs["expl_attention_mask"] = expl_enc["attention_mask"]
    model_inputs["expl_labels"] = expl_enc["labels"]

    # Forward reasoning task — skip verify samples
    forward_texts = ["" if iv else f"forward_{t}: {inp}" for inp, t, iv in zip(inputs, task_types, is_verify)]
    forward_texts = _apply_chat_template(tokenizer, forward_texts, has_chat_template)
    forward_reasoning = _fill_none(examples.get("forward_reasoning"), linearized)
    forward_reasoning = ["" if iv else fr for fr, iv in zip(forward_reasoning, is_verify)]
    fr_enc = _causal_tokenize_pair(tokenizer, forward_texts, forward_reasoning, max_input_len, max_output_len)
    for i in range(len(fr_enc["labels"])):
        if is_verify[i]:
            fr_enc["labels"][i] = [-100] * len(fr_enc["labels"][i])
    model_inputs["fr_input_ids"] = fr_enc["input_ids"]
    model_inputs["fr_attention_mask"] = fr_enc["attention_mask"]
    model_inputs["fr_labels"] = fr_enc["labels"]

    # Verify task (Module B): verify_input → verify_target
    # For verify_* samples, this is the primary task
    # For standard samples, this is an auxiliary task (skip if no verify data)
    verify_inputs_raw = _batched_get(examples, "verify_input", len(inputs), "")
    verify_targets_raw = _batched_get(examples, "verify_target", len(inputs), "")
    has_verify = [_has_text(vi) and _has_text(vt) for vi, vt in zip(verify_inputs_raw, verify_targets_raw)]
    vr_texts = [f"{t}: {vi}" if hv else "" for t, vi, hv in zip(task_types, verify_inputs_raw, has_verify)]
    vr_texts = _apply_chat_template(tokenizer, vr_texts, has_chat_template)
    vr_enc = _causal_tokenize_pair(tokenizer, vr_texts, verify_targets_raw, max_input_len, max_output_len)
    for i in range(len(vr_enc["labels"])):
        if not has_verify[i]:
            vr_enc["labels"][i] = [-100] * len(vr_enc["labels"][i])
    model_inputs["vr_input_ids"] = vr_enc["input_ids"]
    model_inputs["vr_attention_mask"] = vr_enc["attention_mask"]
    model_inputs["vr_labels"] = vr_enc["labels"]

    # Contrastive learning: RE-only, positive samples (forward_reasoning -> linearized)
    # Always return the same fields so datasets.map sees a stable schema.
    forward_reasonings = _fill_none(examples.get("forward_reasoning"), [""] * len(inputs))
    re_mask = [t == "re" and not iv and bool(fr and fr.strip()) for t, fr, iv in zip(task_types, forward_reasonings, is_verify)]
    cl_pos_texts = [f"contrastive: {inp}" if mask else "" for inp, mask in zip(inputs, re_mask)]
    cl_pos_texts = _apply_chat_template(tokenizer, cl_pos_texts, has_chat_template)
    cl_pos_enc = _causal_tokenize_pair(tokenizer, cl_pos_texts, forward_reasonings, max_input_len, max_output_len)
    for i in range(len(cl_pos_enc["labels"])):
        if not re_mask[i]:
            cl_pos_enc["labels"][i] = [-100] * len(cl_pos_enc["labels"][i])
    model_inputs["cl_pos_input_ids"] = cl_pos_enc["input_ids"]
    model_inputs["cl_pos_attention_mask"] = cl_pos_enc["attention_mask"]
    model_inputs["cl_pos_labels"] = cl_pos_enc["labels"]
    model_inputs["cl_neg_input_ids"] = pred_enc["input_ids"]
    model_inputs["cl_neg_attention_mask"] = pred_enc["attention_mask"]
    model_inputs["cl_neg_labels"] = pred_enc["labels"]

    # Candidate-level contrastive (QCRD migration): separate pos/neg inputs.
    # Keep these fields present for every batch and mask inactive samples.
    cl_cand_pos_inputs_raw = examples.get("cl_cand_pos_input", [""] * len(inputs))
    cl_cand_neg_inputs_raw = examples.get("cl_cand_neg_input", [""] * len(inputs))
    cl_cand_pos_targets = examples.get("cl_cand_pos_target", [""] * len(inputs))
    cl_cand_neg_targets = examples.get("cl_cand_neg_target", [""] * len(inputs))
    has_cl_cand = [bool(c and c.strip()) for c in cl_cand_pos_inputs_raw]

    cl_cand_pos_texts = _apply_chat_template(tokenizer, cl_cand_pos_inputs_raw, has_chat_template)
    cl_cand_pos_enc = _causal_tokenize_pair(tokenizer, cl_cand_pos_texts, cl_cand_pos_targets, max_input_len, max_output_len)
    for i in range(len(cl_cand_pos_enc["labels"])):
        if not has_cl_cand[i]:
            cl_cand_pos_enc["labels"][i] = [-100] * len(cl_cand_pos_enc["labels"][i])
    model_inputs["cl_cand_pos_input_ids"] = cl_cand_pos_enc["input_ids"]
    model_inputs["cl_cand_pos_attention_mask"] = cl_cand_pos_enc["attention_mask"]
    model_inputs["cl_cand_pos_labels"] = cl_cand_pos_enc["labels"]

    cl_cand_neg_texts = _apply_chat_template(tokenizer, cl_cand_neg_inputs_raw, has_chat_template)
    cl_cand_neg_enc = _causal_tokenize_pair(tokenizer, cl_cand_neg_texts, cl_cand_neg_targets, max_input_len, max_output_len)
    for i in range(len(cl_cand_neg_enc["labels"])):
        if not has_cl_cand[i]:
            cl_cand_neg_enc["labels"][i] = [-100] * len(cl_cand_neg_enc["labels"][i])
    model_inputs["cl_cand_neg_input_ids"] = cl_cand_neg_enc["input_ids"]
    model_inputs["cl_cand_neg_attention_mask"] = cl_cand_neg_enc["attention_mask"]
    model_inputs["cl_cand_neg_labels"] = cl_cand_neg_enc["labels"]

    cl_cand_quality = examples.get("cl_cand_quality", [1.0] * len(inputs))
    model_inputs["cl_cand_quality"] = [float(q) if active else 0.0 for q, active in zip(cl_cand_quality, has_cl_cand)]

    # CODI: Student 任务 (隐空间推理)
    if codi_enabled:
        ct_token = " <ct>" * codi_num_thoughts
        codi_student_texts = []
        for inp, t, ents, iv in zip(inputs, task_types, all_entities, is_verify):
            if iv:
                codi_student_texts.append("")
            elif t == "re" and pipeline_re and ents:
                filtered_ents = filter_re_candidate_entities(ents, inp)
                codi_student_texts.append(f"{format_re_predict_prompt(inp, filtered_ents)} <bot>{ct_token} <eot>")
            else:
                base_prompt = format_ner_predict_prompt(inp) if t == "ner" else f"predict_{t}: {inp}"
                codi_student_texts.append(f"{base_prompt} <bot>{ct_token} <eot>")
        codi_student_texts = _apply_chat_template(tokenizer, codi_student_texts, has_chat_template)
        codi_enc = _causal_tokenize_pair(tokenizer, codi_student_texts, pipeline_labels, max_input_len, max_output_len)
        for i in range(len(codi_enc["labels"])):
            if is_verify[i]:
                codi_enc["labels"][i] = [-100] * len(codi_enc["labels"][i])
        model_inputs["codi_student_input_ids"] = codi_enc["input_ids"]
        model_inputs["codi_student_attention_mask"] = codi_enc["attention_mask"]
        model_inputs["codi_student_labels"] = codi_enc["labels"]

    model_inputs["task_type"] = task_types
    return model_inputs


def main():
    cfg = Config.from_args()
    dist_info = configure_process_for_distributed()
    maybe_enable_tf32(cfg)

    set_seed(cfg.seed)
    setup_logging(cfg.output_dir)

    # Reduce duplicate logs from non-zero ranks.
    if not is_main_process():
        logging.getLogger().setLevel(logging.WARNING)

    logger.info(f"Config: {cfg}")
    logger.info(f"Detected model_type: {cfg.model_type}")
    logger.info(
        f"Distributed context: world_size={dist_info['world_size']}, "
        f"rank={dist_info['rank']}, local_rank={dist_info['local_rank']}, "
        f"cuda_available={torch.cuda.is_available()}"
    )

    is_causal = cfg.model_type == "causal"

    # Load tokenizer and model
    logger.info(f"Loading model: {cfg.model_name}")
    config = AutoConfig.from_pretrained(cfg.model_name)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=False)

    # Ensure pad_token exists for CausalLM
    if is_causal and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left padding is critical for causal LM batch generation
    if is_causal:
        tokenizer.padding_side = "left"

    model_load_kwargs = {
        "config": config,
        "low_cpu_mem_usage": bool(cfg_get(cfg, "low_cpu_mem_usage", True)),
    }
    torch_dtype = resolve_torch_dtype(cfg)
    if torch_dtype is not None:
        model_load_kwargs["torch_dtype"] = torch_dtype

    attn_impl = cfg_get(cfg, "attn_implementation", None)
    if attn_impl:
        model_load_kwargs["attn_implementation"] = attn_impl

    if is_causal:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **model_load_kwargs)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name, **model_load_kwargs)

    # Add CODI special tokens before LoRA
    if cfg.codi_enabled and is_causal:
        special_tokens = {"additional_special_tokens": ["<bot>", "<eot>", "<ct>"]}
        tokenizer.add_special_tokens(special_tokens)
        model.resize_token_embeddings(len(tokenizer))
        logger.info(f"Added CODI special tokens: <bot>, <eot>, <ct>. Vocab size: {len(tokenizer)}")

    # Detect if tokenizer has chat template (for CausalLM instruct models)
    has_chat_template = False
    if is_causal:
        try:
            tokenizer.apply_chat_template([{"role": "user", "content": "test"}], tokenize=False)
            has_chat_template = True
            logger.info("Using chat template for instruct model")
        except Exception:
            logger.info("No chat template found, using plain text format")

    # Apply LoRA if configured
    if cfg.use_lora:
        logger.info("Applying LoRA")
        lora_targets = [target.strip() for target in cfg.lora_target_modules.split(",") if target.strip()]
        task_type = TaskType.CAUSAL_LM if is_causal else TaskType.SEQ_2_SEQ_LM
        lora_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=lora_targets,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type=task_type,
        )
        model = get_peft_model(model, lora_config)
        if cfg.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            # Required for gradient checkpointing with PEFT/LoRA on CausalLMs.
            model.enable_input_require_grads()
        model.print_trainable_parameters()

    # Disable use_cache for gradient checkpointing compatibility
    if cfg.gradient_checkpointing and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # Note: gradient_checkpointing is handled by TrainingArguments in the Trainer
    # Do NOT call model.gradient_checkpointing_enable() manually before Trainer init
    # as it causes DDP parameter state mismatch across ranks

    # Load dataset
    logger.info(f"Loading dataset from {cfg.dataset_dir}")
    dataset = load_dataset(cfg.dataset_dir, pipeline_re=cfg.pipeline_re)

    for split in ["train", "val", "test"]:
        if split not in dataset:
            continue
        rows = [dict(s) for s in dataset[split]]
        for row in rows:
            task_type = row.get("task_type")
            if task_type is None:
                task_type = "re" if row.get("relations") else "ner"
                row["task_type"] = task_type
            row["linearized"] = build_restricted_target(row, task_type, pipeline_re=cfg.pipeline_re)
        if split == "train":
            rows = select_train_subset(rows, cfg.max_train_samples, cfg.seed)
        else:
            limit = cfg.max_eval_samples if split == "val" else cfg.max_test_samples
            if limit is not None:
                rows = rows[:min(limit, len(rows))]
        dataset[split] = dataset[split].from_list(rows)

    # Load augmented data if available
    use_augmented = bool(getattr(cfg, 'sprd_enabled', False)) and bool(cfg.augmented_path)
    if use_augmented and not os.path.exists(cfg.augmented_path):
        raise FileNotFoundError(
            f"SPRD enabled but augmented_path not found: {cfg.augmented_path}. "
            "Run src/augment_sprd.py first to generate augmented training data."
        )
    if use_augmented and os.path.exists(cfg.augmented_path):
        logger.info(f"Loading augmented data from {cfg.augmented_path}")
        augmented = load_augmented(cfg.augmented_path)

        # Separate hard negatives from main samples
        # P0-2: Keep ALL non-hard-negative samples (gold labels are always valid).
        # Use is_consistent as quality signal for evidence, not as death switch.
        hard_negatives_list = [s for s in augmented if s.get("is_hard_negative", False)]
        non_negative = [s for s in augmented if not s.get("is_hard_negative", False)]

        # Quality masking: mask evidence for inconsistent or low-quality samples
        # (but keep the sample — gold predict target is still valid)
        MIN_EVIDENCE_LEN = 20
        evidence_masked = 0
        for s in non_negative:
            is_consistent = s.get("is_consistent", True)
            fwd = s.get("forward_reasoning", "")
            if not is_consistent or len(fwd.strip()) < MIN_EVIDENCE_LEN:
                # Mask evidence: don't use for explain/forward loss
                s["forward_reasoning"] = ""
                s["purified_evidence"] = ""
                evidence_masked += 1
        consistent = non_negative  # All non-negative samples are kept
        if evidence_masked:
            logger.info(f"Quality masking: masked evidence for {evidence_masked} inconsistent/low-quality samples")
        logger.info(f"Samples: {len(consistent)}, Hard negatives: {len(hard_negatives_list)}")

        max_verify_examples_per_sample = cfg_get(cfg, "max_verify_examples_per_sample", None)
        if max_verify_examples_per_sample is not None:
            max_verify_examples_per_sample = max(0, int(max_verify_examples_per_sample))
            logger.info(f"Limiting nested verify examples to {max_verify_examples_per_sample} per augmented task")

        max_hard_negative_samples = cfg_get(cfg, "max_hard_negative_samples", None)
        if max_hard_negative_samples is not None:
            max_hard_negative_samples = max(0, int(max_hard_negative_samples))
            if len(hard_negatives_list) > max_hard_negative_samples:
                logger.info(
                    f"Subsampling hard negatives: {len(hard_negatives_list)} -> {max_hard_negative_samples}"
                )
                import random
                rng = random.Random(cfg.seed)
                hard_negatives_list = rng.sample(hard_negatives_list, max_hard_negative_samples)

        # Regenerate linearized for all augmented samples
        for s in augmented:
            task_type = s.get("task_type") or ("ner" if not s.get("relations") else "re")
            s["task_type"] = task_type
            s["linearized"] = build_restricted_target(s, task_type, pipeline_re=cfg.pipeline_re)

        # Build lookup by (text, task_type) — each task gets its own augmented evidence
        aug_by_key = {}
        for s in consistent:
            key = (s["text"], s.get("task_type", "ner"))
            aug_by_key[key] = s

        # Generate simple structured evidence from gold labels
        # P2-1: Format matches Module A prompt output (EVIDENCE_SPAN, CONTEXT_TRIGGER, etc.)
        def _simple_evidence_ner(sample):
            parts = []
            for e in filter_entities_to_restricted_schema(sample.get("entities", []), text=sample.get("text", "")):
                parts.append(
                    f"[ENTITY] {e['text']}\n"
                    f"[TYPE] {e['label']}\n"
                    f"[EVIDENCE_SPAN] {e['text']}\n"
                    f"[CONTEXT_TRIGGER] {e['text']}\n"
                    f"[BOUNDARY_REASON] exact gold span from annotation\n"
                    f"[SCHEMA_NOTE] {e['label']} type entity"
                )
            return "\n\n".join(parts)

        def _simple_evidence_re(sample):
            parts = []
            entities = filter_entities_to_restricted_schema(sample.get("entities", []), text=sample.get("text", ""))
            for r in filter_relations_to_restricted_schema(sample.get("relations", []), entities=entities):
                parts.append(
                    f"[HEAD] {r['head']} ([TYPE] {r['head_type']})\n"
                    f"[RELATION] {r['label']}\n"
                    f"[TAIL] {r['tail']} ([TYPE] {r['tail_type']})\n"
                    f"[EVIDENCE_SENTENCE] {r['head']} ... {r['tail']}\n"
                    f"[TRIGGER] {r['label']}\n"
                    f"[SCHEMA] {r['head_type']}-{r['label']}-{r['tail_type']}\n"
                    f"[HEAD_ROLE] subject\n"
                    f"[TAIL_ROLE] object"
                )
            return "\n\n".join(parts)

        def _score_negative_candidate(sample, neg, source):
            """Score a negative candidate for quality-weighted contrastive loss.

            P1-5: Higher score = harder/more informative negative.
            Components:
              - Schema validity: schema-valid negatives are harder (0.4)
              - Source: teacher_conflict > discovery_false_positive > schema_invalid (0.3)
              - Text evidence: neg text appears in sample text (0.2)
              - Base: 0.1
            """
            score = 0.1
            # Schema validity: schema-valid unsupported is the hardest
            neg_type = neg.get("negative_type", "")
            if neg_type in ("schema_valid_hard", "head_tail_swap", "cross_entity"):
                score += 0.4  # schema-valid = hardest
            elif neg_type == "false_positive":
                score += 0.3  # LLM thought it existed
            elif neg_type == "schema_invalid":
                score += 0.1  # easy to reject

            # Source quality
            if source == "teacher_conflict":
                score += 0.3
            elif source == "discovery_false_positive":
                score += 0.2
            else:
                score += 0.1

            # Text evidence: does neg appear in text?
            text = _normalize_text(sample.get("text", ""))
            neg_head = _normalize_text(neg.get("head", ""))
            neg_tail = _normalize_text(neg.get("tail", ""))
            if neg_head and neg_tail and neg_head in text and neg_tail in text:
                score += 0.2
            elif neg_head and neg_head in text:
                score += 0.1

            return min(score, 1.0)

        def _find_positive_relation_for_negative(sample, neg):
            """Find a gold relation to pair with a negative for contrastive learning.

            P0-4: For schema_invalid / discovery_false_positive negatives,
            we need a positive from gold to form the contrastive pair.
            """
            gold_rels = sample.get("relations", [])
            if not gold_rels:
                return None
            # Prefer same head entity
            neg_head = _normalize_text(neg.get("head", ""))
            for r in gold_rels:
                if _normalize_text(r["head"]) == neg_head:
                    return r
            # Fallback: any gold relation
            return gold_rels[0]

        def _build_candidate_contrastive(sample, task_type, contrastive_candidates):
            """Build candidate-level contrastive pairs (QCRD migration).

            Supports three negative sources:
            1. teacher_conflict: has both positive and negative
            2. schema_invalid: negative only, find positive from gold
            3. discovery_false_positive: negative only, find positive from gold

            Returns (pos_input, pos_target, neg_input, neg_target, quality_score).
            """
            if task_type != "re" or not contrastive_candidates:
                return "", "", "", "", 1.0

            SUPPORTED_SOURCES = {"teacher_conflict", "schema_invalid", "discovery_false_positive"}

            for cand in contrastive_candidates:
                source = cand.get("source", "")
                if source not in SUPPORTED_SOURCES:
                    continue

                neg = cand.get("negative")
                if not neg:
                    continue

                if source == "teacher_conflict":
                    pos = cand.get("positive")
                    if not pos:
                        continue
                else:
                    # schema_invalid / discovery_false_positive: find positive from gold
                    pos = _find_positive_relation_for_negative(sample, neg)
                    if not pos:
                        continue

                head = pos.get("head", pos.get("text", ""))
                head_type = pos.get("head_type", pos.get("label", ""))
                tail = pos.get("tail", "")
                tail_type = pos.get("tail_type", "")
                pos_rel = pos.get("label", "")
                neg_rel = neg.get("label", "")

                pos_rel_item = {
                    "head": head,
                    "head_type": head_type,
                    "label": pos_rel,
                    "tail": tail,
                    "tail_type": tail_type,
                }
                neg_rel_item = {
                    "head": neg.get("head", head),
                    "head_type": neg.get("head_type", head_type),
                    "label": neg_rel,
                    "tail": neg.get("tail", tail),
                    "tail_type": neg.get("tail_type", tail_type),
                }
                if not _is_supported_relation(pos_rel_item) or not _is_supported_relation(neg_rel_item):
                    continue

                # Skip if pos and neg are the same relation (no contrast)
                if pos_rel == neg_rel and source == "teacher_conflict":
                    continue

                # Positive input: correct candidate relation
                pos_str = f"[H] {head} [T] {head_type} [R] {pos_rel} [O] {tail} [T] {tail_type}"
                pos_input = f"candidate_verify: {sample['text']} [CANDIDATE] {pos_str}"
                pos_target = f"[SUPPORTED] Yes [EVIDENCE] {head} ... {tail}"

                # Negative input: wrong candidate relation
                neg_head = neg_rel_item["head"]
                neg_head_type = neg_rel_item["head_type"]
                neg_tail = neg_rel_item["tail"]
                neg_tail_type = neg_rel_item["tail_type"]
                neg_str = f"[H] {neg_head} [T] {neg_head_type} [R] {neg_rel} [O] {neg_tail} [T] {neg_tail_type}"
                neg_input = f"candidate_verify: {sample['text']} [CANDIDATE] {neg_str}"
                neg_target = f"[SUPPORTED] No [EVIDENCE] {neg_head} ... {neg_tail} [ERROR_TYPE] wrong_relation"

                # P1-5: Pre-compute quality score for this negative
                quality = _score_negative_candidate(sample, neg, source)

                return pos_input, pos_target, neg_input, neg_target, quality

            return "", "", "", "", 1.0

        from datasets import Dataset

        def build_forward_reasoning(sample, aug_sample, task_type: str) -> str:
            simple = _simple_evidence_ner(sample) if task_type == "ner" else _simple_evidence_re(sample)
            if not aug_sample:
                return simple
            evidence = str(
                aug_sample.get("purified_evidence")
                or aug_sample.get("forward_reasoning")
                or ""
            ).strip()
            return evidence or simple

        original_list = [s for s in dataset["train"]]
        merged = []
        replaced = 0

        for s in original_list:
            # Use existing task_type from expand_ie_tasks() — do NOT re-infer
            task_type = s.get("task_type")
            if task_type is None:
                task_type = "re" if s.get("relations") else "ner"

            key = (s["text"], task_type)
            new_s = dict(s)
            new_s["task_type"] = task_type
            new_s["linearized"] = build_restricted_target(s, task_type, pipeline_re=cfg.pipeline_re)

            if key in aug_by_key:
                aug = aug_by_key[key]
                new_s["forward_reasoning"] = build_forward_reasoning(s, aug, task_type)
                # Module B: flatten verify examples into separate training instances
                new_s["verify_examples"] = _filter_verify_examples_restricted(aug.get("verify_examples", []))
                new_s["verification_consistent"] = aug.get("verification_consistent", True)
                # Module D: contrastive candidates from teacher conflicts
                # Convert to candidate-level contrastive pairs (QCRD migration)
                contrastive_candidates = aug.get("contrastive_candidates", [])
                new_s["contrastive_candidates"] = contrastive_candidates
                # Build candidate-level contrastive: separate pos/neg inputs
                cl_pos_input, cl_pos_target, cl_neg_input, cl_neg_target, cl_quality = _build_candidate_contrastive(
                    s, task_type, contrastive_candidates
                )
                new_s["cl_cand_pos_input"] = cl_pos_input
                new_s["cl_cand_pos_target"] = cl_pos_target
                new_s["cl_cand_neg_input"] = cl_neg_input
                new_s["cl_cand_neg_target"] = cl_neg_target
                new_s["cl_cand_quality"] = cl_quality
                merged.append(new_s)
                replaced += 1

                # Flatten verify examples as separate training samples.
                verify_examples = _filter_verify_examples_restricted(list(aug.get("verify_examples", []) or []))
                if max_verify_examples_per_sample is not None:
                    verify_examples = verify_examples[:max_verify_examples_per_sample]

                for vex in verify_examples:
                    verify_input = vex.get("verify_input", "")
                    verify_target = vex.get("verify_target", "")
                    if not verify_input or not verify_target:
                        continue
                    verify_s = dict(new_s)
                    verify_s["task_type"] = f"verify_{task_type}"
                    verify_s["verify_input"] = verify_input
                    verify_s["verify_target"] = verify_target
                    verify_s["is_verify_sample"] = True
                    verify_s["cl_cand_pos_input"] = ""
                    verify_s["cl_cand_pos_target"] = ""
                    verify_s["cl_cand_neg_input"] = ""
                    verify_s["cl_cand_neg_target"] = ""
                    verify_s["cl_cand_quality"] = 0.0
                    verify_s["contrastive_candidates"] = []
                    verify_s["forward_reasoning"] = ""
                    verify_s["linearized"] = ""
                    merged.append(verify_s)
            else:
                # No augmented data: generate simple evidence from gold
                if task_type == "ner":
                    new_s.setdefault("forward_reasoning", _simple_evidence_ner(s))
                else:
                    new_s.setdefault("forward_reasoning", _simple_evidence_re(s))
                new_s["verify_examples"] = []
                merged.append(new_s)

        # Hard negatives: enter verify loss only (not predict/explain/forward)
        # Use pre-built verify_input/verify_target from augmentation (not gold entities/relations)
        for neg in hard_negatives_list:
            task_type = neg.get("task_type", "ner")
            verify_input = neg.get("verify_input", "")
            verify_target = neg.get("verify_target", "")
            if not verify_input or not verify_target:
                continue  # Skip malformed hard negatives
            if not _has_supported_verify_candidate(verify_input):
                continue
            verify_s = {
                "text": neg["text"],
                "task_type": f"verify_{task_type}",
                "verify_input": verify_input,
                "verify_target": verify_target,
                "is_hard_negative": True,
                "is_verify_sample": True,
            }
            merged.append(verify_s)

        max_verify_re_ratio = cfg_get(cfg, "max_verify_re_to_predict_ratio", 1.5)
        if max_verify_re_ratio is not None:
            max_verify_re_ratio = max(0.0, float(max_verify_re_ratio))
            predict_re_count = sum(1 for s in merged if s.get("task_type") == "re" and not s.get("is_verify_sample"))
            verify_re_hard = [i for i, s in enumerate(merged) if s.get("task_type") == "verify_re" and s.get("is_hard_negative")]
            verify_re_nested = [i for i, s in enumerate(merged) if s.get("task_type") == "verify_re" and not s.get("is_hard_negative")]
            verify_re_total = len(verify_re_hard) + len(verify_re_nested)
            allowed_verify_re = int(predict_re_count * max_verify_re_ratio)
            if verify_re_total > allowed_verify_re:
                import random
                rng = random.Random(cfg.seed)
                keep_hard = verify_re_hard
                if len(keep_hard) > allowed_verify_re:
                    keep_hard = rng.sample(verify_re_hard, allowed_verify_re)
                remaining = max(allowed_verify_re - len(keep_hard), 0)
                keep_nested = verify_re_nested if len(verify_re_nested) <= remaining else rng.sample(verify_re_nested, remaining)
                keep_verify_re = set(keep_hard) | set(keep_nested)
                old_len = len(merged)
                merged = [
                    s for i, s in enumerate(merged)
                    if s.get("task_type") != "verify_re" or i in keep_verify_re
                ]
                logger.info(
                    "Rebalanced verify_re samples: %d -> %d (predict_re=%d, max_ratio=%.2f)",
                    verify_re_total,
                    len(keep_verify_re),
                    predict_re_count,
                    max_verify_re_ratio,
                )
                logger.info("Dropped %d verify_re samples during rebalancing", old_len - len(merged))

        max_verify_ratio = cfg_get(cfg, "max_verify_to_predict_ratio", None)
        if max_verify_ratio is not None:
            max_verify_ratio = max(0.0, float(max_verify_ratio))
            predict_count = sum(1 for s in merged if not s.get("is_verify_sample"))
            verify_hard = [i for i, s in enumerate(merged) if s.get("is_verify_sample") and s.get("is_hard_negative")]
            verify_nested = [i for i, s in enumerate(merged) if s.get("is_verify_sample") and not s.get("is_hard_negative")]
            verify_total = len(verify_hard) + len(verify_nested)
            allowed_verify_total = int(predict_count * max_verify_ratio)
            if verify_total > allowed_verify_total:
                import random
                rng = random.Random(cfg.seed)
                keep_hard = verify_hard if len(verify_hard) <= allowed_verify_total else rng.sample(verify_hard, allowed_verify_total)
                remaining = max(allowed_verify_total - len(keep_hard), 0)
                keep_nested = verify_nested if len(verify_nested) <= remaining else rng.sample(verify_nested, remaining)
                keep_verify = set(keep_hard) | set(keep_nested)
                old_len = len(merged)
                merged = [
                    s for i, s in enumerate(merged)
                    if not s.get("is_verify_sample") or i in keep_verify
                ]
                logger.info(
                    "Rebalanced total verify samples: %d -> %d (predict=%d, max_ratio=%.2f)",
                    verify_total,
                    len(keep_verify),
                    predict_count,
                    max_verify_ratio,
                )
                logger.info("Dropped %d verify samples during total-ratio rebalancing", old_len - len(merged))

        # HuggingFace Dataset.from_list only keeps columns that exist in the inferred
        # schema. Ensure optional SPRD fields are present on every row so verify/
        # contrastive columns are not silently dropped when the first rows are plain
        # predict samples.
        optional_defaults = {
            "verify_input": "",
            "verify_target": "",
            "is_verify_sample": False,
            "is_hard_negative": False,
            "verification_consistent": True,
            "cl_cand_pos_input": "",
            "cl_cand_pos_target": "",
            "cl_cand_neg_input": "",
            "cl_cand_neg_target": "",
            "cl_cand_quality": 0.0,
        }
        for row in merged:
            for key, default in optional_defaults.items():
                row.setdefault(key, default)

        dataset["train"] = Dataset.from_list(merged)
        n_predict = sum(1 for s in merged if not s.get("is_verify_sample"))
        n_verify = sum(1 for s in merged if s.get("is_verify_sample"))
        verify_ratio = n_verify / max(n_predict, 1)
        predict_ner = sum(1 for s in merged if s.get("task_type") == "ner" and not s.get("is_verify_sample"))
        predict_re = sum(1 for s in merged if s.get("task_type") == "re" and not s.get("is_verify_sample"))
        verify_ner = sum(1 for s in merged if s.get("task_type") == "verify_ner")
        verify_re = sum(1 for s in merged if s.get("task_type") == "verify_re")
        logger.info(
            f"Final train set: {len(merged)} "
            f"({n_predict} predict + {n_verify} verify, {replaced} augmented, "
            f"verify/predict={verify_ratio:.2f})"
        )
        logger.info(
            "Task mix: ner=%d re=%d verify_ner=%d verify_re=%d",
            predict_ner,
            predict_re,
            verify_ner,
            verify_re,
        )
        if verify_ratio > 4.0:
            logger.warning(
                "Verification samples dominate training (verify/predict=%.2f). "
                "Consider setting max_verify_examples_per_sample or max_hard_negative_samples.",
                verify_ratio,
            )

    # Tokenize
    logger.info("Tokenizing datasets")
    original_cols = list(dataset["train"].column_names)

    # For pipeline RE, ensure entities column is preserved
    if cfg.pipeline_re and "entities" not in dataset["train"].column_names:
        logger.warning("Pipeline RE enabled but no entities column found, disabling pipeline_re")
        cfg.pipeline_re = False

    if is_causal:
        # CausalLM tokenization
        tokenized = dataset.map(
            lambda examples: tokenize_causal_combined(
                examples, tokenizer, cfg.max_input_length, cfg.max_output_length,
                pipeline_re=cfg.pipeline_re, has_chat_template=has_chat_template,
                codi_enabled=cfg.codi_enabled, codi_num_thoughts=cfg.codi_num_thoughts,
            ),
            batched=True,
            desc="Tokenizing (CausalLM)",
        )
    else:
        tokenize_fn = get_tokenize_fn(cfg.mode)
        tokenized = dataset.map(
            lambda examples: tokenize_fn(examples, tokenizer, cfg.max_input_length, cfg.max_output_length, pipeline_re=cfg.pipeline_re) if cfg.mode == "combined" else tokenize_fn(examples, tokenizer, cfg.max_input_length, cfg.max_output_length),
            batched=True,
            desc="Tokenizing",
        )

    # Remove original columns that are no longer needed, but preserve task_type
    for split in tokenized:
        cols_to_drop = [c for c in original_cols if c in tokenized[split].column_names and c != "task_type"]
        if cols_to_drop:
            tokenized[split] = tokenized[split].remove_columns(cols_to_drop)

    # Determine task type for metrics
    sample_task = "mixed"  # Always use mixed mode since we have both NER and RE samples

    # Training arguments
    eval_strategy = _normalize_eval_strategy(cfg.eval_strategy)
    load_best_model = eval_strategy != "no"
    save_strategy = eval_strategy if eval_strategy in {"steps", "epoch"} else "steps"

    if is_causal:
        # Multi-GPU CausalLM training. Trainer/Accelerate will initialize DDP/DeepSpeed.
        ds_config = resolve_deepspeed_config(cfg)
        if ds_config:
            logger.info(f"Using DeepSpeed config: {ds_config}")
        else:
            logger.info("DeepSpeed disabled or config not found; using standard DDP/single-GPU.")

        training_kwargs = dict(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            per_device_eval_batch_size=cfg.per_device_eval_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            warmup_ratio=cfg.warmup_ratio,
            fp16=cfg.fp16 and torch.cuda.is_available(),
            bf16=cfg.bf16 and torch.cuda.is_available(),
            gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataloader_num_workers=cfg.dataloader_num_workers,
            dataloader_pin_memory=bool(cfg_get(cfg, "dataloader_pin_memory", True)),
            dataloader_persistent_workers=bool(cfg_get(cfg, "dataloader_persistent_workers", False)),
            ddp_find_unused_parameters=cfg.ddp_find_unused_parameters,
            ddp_bucket_cap_mb=cfg_get(cfg, "ddp_bucket_cap_mb", 25),
            ddp_broadcast_buffers=bool(cfg_get(cfg, "ddp_broadcast_buffers", False)),
            ddp_timeout=int(cfg_get(cfg, "ddp_timeout", 1800)),
            max_grad_norm=float(cfg_get(cfg, "max_grad_norm", 1.0)),
            optim=cfg_get(cfg, "optim", "adamw_torch"),
            lr_scheduler_type=cfg_get(cfg, "lr_scheduler_type", "cosine"),
            torch_compile=bool(cfg_get(cfg, "torch_compile", False)),
            eval_strategy=eval_strategy,
            eval_steps=cfg.eval_steps,
            save_strategy=save_strategy,
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            load_best_model_at_end=load_best_model,
            metric_for_best_model="eval_avg_f1",
            greater_is_better=True,
            logging_dir=os.path.join(cfg.output_dir, "logs"),
            logging_steps=cfg.logging_steps,
            report_to=cfg_get(cfg, "report_to", "none"),
            remove_unused_columns=False,
            save_safetensors=True,
            save_on_each_node=bool(cfg_get(cfg, "save_on_each_node", False)),
            seed=cfg.seed,
            data_seed=cfg.seed,
            deepspeed=ds_config,
        )
        training_args = TrainingArguments(**filter_training_args_kwargs(TrainingArguments, training_kwargs))
    else:
        seq2seq_kwargs = dict(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            per_device_eval_batch_size=cfg.per_device_eval_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            warmup_ratio=cfg.warmup_ratio,
            fp16=cfg.fp16 and torch.cuda.is_available(),
            bf16=cfg.bf16 and torch.cuda.is_available(),
            gradient_checkpointing=cfg.gradient_checkpointing,
            dataloader_num_workers=cfg.dataloader_num_workers,
            dataloader_pin_memory=bool(cfg_get(cfg, "dataloader_pin_memory", True)),
            dataloader_persistent_workers=bool(cfg_get(cfg, "dataloader_persistent_workers", False)),
            ddp_find_unused_parameters=cfg.ddp_find_unused_parameters,
            ddp_bucket_cap_mb=cfg_get(cfg, "ddp_bucket_cap_mb", 25),
            ddp_broadcast_buffers=bool(cfg_get(cfg, "ddp_broadcast_buffers", False)),
            ddp_timeout=int(cfg_get(cfg, "ddp_timeout", 1800)),
            max_grad_norm=float(cfg_get(cfg, "max_grad_norm", 1.0)),
            optim=cfg_get(cfg, "optim", "adamw_torch"),
            lr_scheduler_type=cfg_get(cfg, "lr_scheduler_type", "cosine"),
            eval_strategy=eval_strategy,
            eval_steps=cfg.eval_steps,
            save_strategy=save_strategy,
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            load_best_model_at_end=load_best_model,
            metric_for_best_model="eval_avg_f1",
            greater_is_better=True,
            predict_with_generate=True,
            generation_max_length=cfg.max_output_length,
            logging_dir=os.path.join(cfg.output_dir, "logs"),
            logging_steps=cfg.logging_steps,
            report_to=cfg_get(cfg, "report_to", "none"),
            remove_unused_columns=False,
            save_safetensors=True,
            save_on_each_node=bool(cfg_get(cfg, "save_on_each_node", False)),
            seed=cfg.seed,
            data_seed=cfg.seed,
        )
        training_args = Seq2SeqTrainingArguments(**filter_training_args_kwargs(Seq2SeqTrainingArguments, seq2seq_kwargs))

    # Data collator
    if is_causal:
        data_collator = CausalLMDataCollator(
            tokenizer=tokenizer,
            mode="combined",
            max_length=cfg.max_input_length + cfg.max_output_length,
        )
    else:
        data_collator = UIEDataCollator(
            mode=cfg.mode,
            tokenizer=tokenizer,
            padding="longest",
        )

    # Compute metrics
    # Get task types for validation set for mixed mode evaluation
    val_task_types = None
    if sample_task == "mixed" and "val" in dataset:
        val_task_types = dataset["val"]["task_type"]
    compute_metrics = build_compute_metrics(tokenizer, sample_task, task_types=val_task_types)

    # Load schema for QualityScorer and prompt injection
    schema = None
    schema_config_path = getattr(cfg, 'schema_config_path', None)
    if schema_config_path:
        schema = load_schema(config_path=schema_config_path)
        logger.info(f"Loaded schema from {schema_config_path}")

    # Trainer
    if is_causal:
        if getattr(cfg, 'sprd_enabled', False):
            trainer = SPRDTrainer(
                contrastive_enabled=cfg.contrastive_enabled,
                contrastive_lambda=cfg.contrastive_lambda,
                contrastive_margin=cfg.contrastive_margin,
                contrastive_temperature=cfg.contrastive_temperature,
                contrastive_sample_interval=cfg.contrastive_sample_interval,
                ddp_static_loss=bool(cfg_get(cfg, "ddp_static_loss", True)),
                disable_expl_loss=bool(cfg_get(cfg, "disable_expl_loss", False)),
                ner_alpha=getattr(cfg, 'ner_alpha', 0.85),
                ner_beta=getattr(cfg, 'ner_beta', 0.10),
                ner_gamma=getattr(cfg, 'ner_gamma', 0.05),
                re_alpha=getattr(cfg, 're_alpha', 0.60),
                re_beta=getattr(cfg, 're_beta', 0.20),
                re_gamma=getattr(cfg, 're_gamma', 0.10),
                schema=schema,
                mode="combined",
                alpha=cfg.alpha,
                beta=cfg.beta,
                gamma=cfg.gamma,
                model=model,
                args=training_args,
                train_dataset=tokenized["train"],
                eval_dataset=tokenized.get("val", tokenized.get("test")),
                data_collator=data_collator,
                processing_class=tokenizer,
                compute_metrics=compute_metrics,
            )
            trainer.setup_task_types(tokenized["train"])
        elif cfg.codi_enabled:
            trainer = CODITrainer(
                codi_enabled=cfg.codi_enabled,
                codi_num_thoughts=cfg.codi_num_thoughts,
                codi_lambda=cfg.codi_lambda,
                codi_teacher_weight=cfg.codi_teacher_weight,
                codi_student_weight=cfg.codi_student_weight,
                contrastive_enabled=cfg.contrastive_enabled,
                contrastive_lambda=cfg.contrastive_lambda,
                contrastive_margin=cfg.contrastive_margin,
                contrastive_temperature=cfg.contrastive_temperature,
                contrastive_sample_interval=cfg.contrastive_sample_interval,
                mode="combined",
                alpha=cfg.alpha,
                beta=cfg.beta,
                gamma=cfg.gamma,
                model=model,
                args=training_args,
                train_dataset=tokenized["train"],
                eval_dataset=tokenized.get("val", tokenized.get("test")),
                data_collator=data_collator,
                processing_class=tokenizer,
                compute_metrics=compute_metrics,
            )
        elif cfg.contrastive_enabled:
            trainer = ContrastiveTrainer(
                contrastive_enabled=cfg.contrastive_enabled,
                contrastive_lambda=cfg.contrastive_lambda,
                contrastive_margin=cfg.contrastive_margin,
                contrastive_temperature=cfg.contrastive_temperature,
                contrastive_sample_interval=cfg.contrastive_sample_interval,
                schema=schema,
                mode="combined",
                alpha=cfg.alpha,
                beta=cfg.beta,
                gamma=cfg.gamma,
                model=model,
                args=training_args,
                train_dataset=tokenized["train"],
                eval_dataset=tokenized.get("val", tokenized.get("test")),
                data_collator=data_collator,
                processing_class=tokenizer,
                compute_metrics=compute_metrics,
            )
        else:
            trainer = CausalLMTrainer(
                mode="combined",
                alpha=cfg.alpha,
                beta=cfg.beta,
                gamma=cfg.gamma,
                model=model,
                args=training_args,
                train_dataset=tokenized["train"],
                eval_dataset=tokenized.get("val", tokenized.get("test")),
                data_collator=data_collator,
                processing_class=tokenizer,
                compute_metrics=compute_metrics,
            )
    else:
        trainer = UIETrainer(
            mode=cfg.mode,
            alpha=cfg.alpha,
            beta=cfg.beta,
            gamma=cfg.gamma,
            verify_weight=cfg_get(cfg, "verify_weight", 0.1),
            model=model,
            args=training_args,
            train_dataset=tokenized["train"],
            eval_dataset=tokenized.get("val", tokenized.get("test")),
            data_collator=data_collator,
            processing_class=tokenizer,
            compute_metrics=compute_metrics,
        )

    # Train
    loss_log_path = os.path.join(cfg.output_dir, "loss.log")
    trainer.add_callback(LossLogCallback(loss_log_path))
    trainer.add_callback(ProgressLogCallback())
    logger.info(f"Training loss log: {loss_log_path}")
    logger.info("Starting training")
    trainer.train()

    if is_main_process():
        # Save
        logger.info(f"Saving model to {cfg.output_dir}")
        save_path = os.path.join(cfg.output_dir, "final")
        if is_causal and cfg.use_lora:
            merge_lora = bool(cfg_get(cfg, "merge_lora_after_train", False))
            raw_model = unwrap_model_for_save(trainer)

            if merge_lora and hasattr(raw_model, "merge_and_unload"):
                logger.info("Merging LoRA weights with base model")
                merged_model = raw_model.merge_and_unload()
                merged_model.save_pretrained(save_path, safe_serialization=True)
            else:
                # Multi-GPU/DeepSpeed-safe default: save PEFT adapter.
                # evaluate.py should load this adapter with the base model.
                logger.info("Saving LoRA adapter without merging")
                raw_model.save_pretrained(save_path, safe_serialization=True)
        else:
            trainer.save_model(save_path)
        tokenizer.save_pretrained(save_path)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        if is_main_process() and "test" in tokenized:
            logger.info("Skipping final evaluation under distributed training; run src/evaluate.py separately on the saved model")
    else:
        # Final evaluation
        if "test" in tokenized:
            logger.info("Running final evaluation on test set")
            # Rebuild compute_metrics with test task_types (may differ from val)
            test_task_types = None
            if sample_task == "mixed" and "test" in dataset:
                test_task_types = dataset["test"]["task_type"]
            if test_task_types is not None:
                trainer.compute_metrics = build_compute_metrics(tokenizer, sample_task, task_types=test_task_types)
            results = trainer.evaluate(tokenized["test"])
            logger.info(f"Test results: {results}")
            with open(os.path.join(cfg.output_dir, "test_results.json"), "w") as f:
                json.dump(results, f, indent=2)

    cleanup_distributed()


if __name__ == "__main__":
    main()
