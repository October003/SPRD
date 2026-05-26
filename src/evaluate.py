import os
import re
import glob
import json
import argparse
import logging
from typing import List, Dict, Any, Optional, Tuple

import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoTokenizer

from data_loader import (
    load_jsonl,
    linearize_sample,
    linearize_entities,
    linearize_relations,
    expand_ie_tasks,
    filter_entities_to_restricted_schema,
    filter_relations_to_restricted_schema,
)
from metrics import parse_model_output, compute_metrics_mixed
from schema import is_locatable, load_schema, DEFAULT_ENTITY_TYPES, DEFAULT_RELATION_TYPES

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


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _find_all_spans(text: str, mention: str) -> List[Dict[str, int]]:
    """Find all exact character spans of mention in text.

    Offsets are Python character offsets: start inclusive, end exclusive.
    """
    if not text or not mention:
        return []
    spans = []
    start = 0
    while True:
        idx = text.find(mention, start)
        if idx < 0:
            break
        spans.append({"start": idx, "end": idx + len(mention)})
        start = idx + max(len(mention), 1)
    return spans


def _attach_entity_offsets(entities: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
    """Attach character offsets to parsed entities by exact span matching.

    If the same mention appears multiple times, occurrences are assigned in order.
    If no exact match is found, start/end are set to -1.
    """
    used = set()
    out = []
    for ent in entities or []:
        item = dict(ent)
        mention = str(item.get("text", ""))
        candidates = _find_all_spans(text, mention)

        chosen = None
        for sp in candidates:
            key = (sp["start"], sp["end"], mention)
            if key not in used:
                chosen = sp
                used.add(key)
                break

        if chosen is None:
            item["start"] = -1
            item["end"] = -1
        else:
            item["start"] = chosen["start"]
            item["end"] = chosen["end"]
        out.append(item)
    return out


def _entity_offset_map(entities: List[Dict[str, Any]]) -> Dict[Tuple[str, str], List[Dict[str, int]]]:
    """Build offset lookup keyed by lower(text), upper(label)."""
    mapping: Dict[Tuple[str, str], List[Dict[str, int]]] = {}
    for ent in entities or []:
        key = (str(ent.get("text", "")).lower(), str(ent.get("label", "")).upper())
        mapping.setdefault(key, []).append({
            "start": int(ent.get("start", -1)),
            "end": int(ent.get("end", -1)),
        })
    return mapping


def _attach_relation_offsets(
    relations: List[Dict[str, Any]],
    text: str,
    entities_with_offsets: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Attach head/tail offsets to relations.

    Prefer offsets from predicted entities; fall back to exact string matching in text.
    """
    ent_map = _entity_offset_map(entities_with_offsets or [])
    usage: Dict[Tuple[str, str], int] = {}

    out = []
    for rel in relations or []:
        item = dict(rel)

        h_key = (str(item.get("head", "")).lower(), str(item.get("head_type", "")).upper())
        t_key = (str(item.get("tail", "")).lower(), str(item.get("tail_type", "")).upper())

        def choose_from_map(key):
            arr = ent_map.get(key, [])
            idx = usage.get(key, 0)
            if idx < len(arr):
                usage[key] = idx + 1
                return arr[idx]
            return None

        h_span = choose_from_map(h_key)
        t_span = choose_from_map(t_key)

        if h_span is None:
            spans = _find_all_spans(text, str(item.get("head", "")))
            h_span = spans[0] if spans else {"start": -1, "end": -1}
        if t_span is None:
            spans = _find_all_spans(text, str(item.get("tail", "")))
            t_span = spans[0] if spans else {"start": -1, "end": -1}

        item["head_start"] = h_span["start"]
        item["head_end"] = h_span["end"]
        item["tail_start"] = t_span["start"]
        item["tail_end"] = t_span["end"]
        out.append(item)

    return out


def parse_with_offsets(
    prediction: str,
    task_type: str,
    text: str,
    entities_for_re: Optional[List[Dict[str, Any]]] = None,
):
    """Parse prediction and attach offsets.

    For NER:
      returns [{"text", "label", "start", "end"}]

    For RE:
      returns [{"head", "head_type", "label", "tail", "tail_type",
                "head_start", "head_end", "tail_start", "tail_end"}]
    """
    parsed = parse_model_output(prediction, task_type)
    if task_type == "ner":
        return _attach_entity_offsets(parsed, text)
    return _attach_relation_offsets(parsed, text, entities_for_re)


def filter_re_candidate_entities(entities: Optional[List[Dict[str, Any]]], text: str) -> List[Dict[str, Any]]:
    return filter_entities_to_restricted_schema(entities or [], text=text)


def build_restricted_gold(sample: Dict, task_type: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    text = sample.get("text", "")
    entities = filter_entities_to_restricted_schema(sample.get("entities", []), text=text)
    relations = filter_relations_to_restricted_schema(sample.get("relations", []), entities=entities)
    if task_type == "ner":
        return entities, [], linearize_entities(entities)
    if task_type == "re":
        return entities, relations, linearize_relations(relations)
    return entities, relations, linearize_sample(sample)


def sanitize_re_predictions(relations: List[Dict[str, Any]], candidates: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if candidates is None:
        entity_types = set(get_active_entity_types())
        relation_types = set(get_active_relation_types())
        filtered = []
        for rel in relations or []:
            head = str(rel.get("head", "")).strip()
            tail = str(rel.get("tail", "")).strip()
            head_type = str(rel.get("head_type", "")).strip().upper()
            tail_type = str(rel.get("tail_type", "")).strip().upper()
            label = str(rel.get("label", "")).strip().upper()
            if not head or not tail:
                continue
            if head_type not in entity_types or tail_type not in entity_types:
                continue
            if label not in relation_types:
                continue
            filtered.append({
                "head": head,
                "head_type": head_type,
                "label": label,
                "tail": tail,
                "tail_type": tail_type,
            })
        return filtered
    return filter_relations_to_restricted_schema(relations or [], entities=candidates or [])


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


def _str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")



def _resolve_dtype(dtype: str = "auto"):
    dtype = (dtype or "auto").lower()
    if dtype == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if torch.cuda.is_available():
            return torch.float16
        return None
    if dtype in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if dtype in {"fp16", "float16", "half"}:
        return torch.float16
    if dtype in {"fp32", "float32"}:
        return torch.float32
    return None


def _safe_to_device(model, device: str, device_map: Optional[str]):
    if device_map:
        return model
    return model.to(device)


def load_model_and_tokenizer(
    model_path: str,
    model_type: str = "seq2seq",
    device: Optional[str] = None,
    dtype: str = "auto",
    device_map: Optional[str] = None,
    base_model_name: Optional[str] = None,
    attn_implementation: Optional[str] = None,
):
    """Load base model or LoRA adapter.

    If model_path contains adapter_config.json, this loads the PEFT adapter on top
    of its recorded base model. This matches the default multi-GPU training path
    where LoRA adapters are saved without merging.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    is_causal = model_type == "causal"
    torch_dtype = _resolve_dtype(dtype)

    logger.info(f"Loading model from {model_path} (model_type={model_type})")

    # Detect LoRA adapter.
    is_lora = os.path.exists(os.path.join(model_path, "adapter_config.json"))

    load_kwargs: Dict[str, Any] = {}
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
    if device_map:
        load_kwargs["device_map"] = device_map
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation

    if is_lora:
        from peft import PeftConfig, PeftModel

        peft_cfg = PeftConfig.from_pretrained(model_path)
        base_name = base_model_name or peft_cfg.base_model_name_or_path
        logger.info(f"Detected LoRA adapter; base model: {base_name}")

        # Prefer adapter tokenizer because it may contain special tokens.
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_name, use_fast=False)

        if is_causal:
            base_model = AutoModelForCausalLM.from_pretrained(base_name, **load_kwargs)
        else:
            base_model = AutoModelForSeq2SeqLM.from_pretrained(base_name, **load_kwargs)

        model = PeftModel.from_pretrained(base_model, model_path)
        model = _safe_to_device(model, device, device_map)
    else:
        config = AutoConfig.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        if is_causal:
            model = AutoModelForCausalLM.from_pretrained(model_path, config=config, **load_kwargs)
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(model_path, config=config, **load_kwargs)
        model = _safe_to_device(model, device, device_map)

    if is_causal:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    model.eval()
    return model, tokenizer, device


def has_chat_template(tokenizer) -> bool:
    try:
        tokenizer.apply_chat_template([{"role": "user", "content": "test"}], tokenize=False)
        return True
    except Exception:
        return False


def apply_chat_template(tokenizer, inputs: List[str], is_causal: bool, enabled: bool) -> List[str]:
    if not is_causal or not enabled:
        return inputs

    formatted = []
    for text in inputs:
        try:
            messages = [{"role": "user", "content": text}]
            formatted.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        except Exception:
            formatted.append(text)
    return formatted


def generate_texts(
    model,
    tokenizer,
    inputs: List[str],
    model_type: str,
    device: str,
    max_input_length: int,
    max_output_length: int,
    batch_size: int = 8,
    num_beams: int = 1,
    do_sample: bool = False,
    temperature: float = 1.0,
    chat_template: bool = True,
) -> List[str]:
    """Generate outputs for a list of plain prompts."""
    is_causal = model_type == "causal"
    use_chat = has_chat_template(tokenizer) if chat_template else False

    preds: List[str] = []
    total = len(inputs)
    for i in range(0, total, batch_size):
        batch_inputs = inputs[i : i + batch_size]
        batch_inputs = apply_chat_template(tokenizer, batch_inputs, is_causal, use_chat)

        enc = tokenizer(
            batch_inputs,
            max_length=max_input_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )

        # Models loaded with device_map=auto should receive tensors on the first parameter device.
        if not hasattr(model, "hf_device_map"):
            enc = enc.to(device)
        else:
            first_device = next(model.parameters()).device
            enc = enc.to(first_device)

        gen_kwargs = {
            "num_beams": num_beams,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            if is_causal:
                outputs = model.generate(
                    **enc,
                    max_new_tokens=max_output_length,
                    **gen_kwargs,
                )
                # CausalLM returns prompt + generation. Remove prompt.
                input_len = enc["input_ids"].shape[1]
                outputs = outputs[:, input_len:]
            else:
                outputs = model.generate(
                    **enc,
                    max_length=max_output_length,
                    early_stopping=True,
                    **gen_kwargs,
                )

        preds.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))
        done = min(i + batch_size, total)
        logger.info(f"Evaluation progress: {done}/{total} ({100.0 * done / max(total, 1):.1f}%)")

    return preds


def generate_texts_vllm(
    model_path: str,
    inputs: List[str],
    max_input_length: int,
    max_output_length: int,
    batch_size: int = 64,
    dtype: str = "auto",
    tensor_parallel_size: int = 1,
    base_model_name: Optional[str] = None,
    lora_path: Optional[str] = None,
    gpu_memory_utilization: float = 0.90,
    trust_remote_code: bool = True,
    chat_template: bool = True,
    temperature: float = 0.0,
) -> List[str]:
    """Generate with vLLM for faster offline batched inference.

    Notes:
      - This is inference-only.
      - If lora_path is provided, model_path/base_model_name should point to base model.
      - Offsets are still computed after generation by exact string matching.
    """
    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except Exception as exc:
        raise RuntimeError(
            "vLLM is not installed or not available in this environment. "
            "Install vLLM in a compatible CUDA environment, or use --inference_backend hf."
        ) from exc

    # Detect LoRA adapter if model_path itself is adapter.
    adapter_config = os.path.join(model_path, "adapter_config.json")
    if lora_path is None and os.path.exists(adapter_config):
        lora_path = model_path

    engine_model = base_model_name or model_path
    if lora_path and engine_model == lora_path:
        raise ValueError(
            "For vLLM LoRA inference, provide --base_model_name as the base model path "
            "and --model_path/--lora_path as the adapter path."
        )

    tokenizer = AutoTokenizer.from_pretrained(lora_path or engine_model, use_fast=False)
    formatted_inputs = inputs
    if chat_template:
        formatted_inputs = []
        for text in inputs:
            try:
                messages = [{"role": "user", "content": text}]
                formatted_inputs.append(
                    tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                )
            except Exception:
                formatted_inputs.append(text)

    llm = LLM(
        model=engine_model,
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=trust_remote_code,
        enable_lora=bool(lora_path),
        max_model_len=max_input_length + max_output_length,
    )
    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_output_length,
    )

    preds: List[str] = []
    lora_request = LoRARequest("sprd_lora", 1, lora_path) if lora_path else None
    total = len(formatted_inputs)

    # vLLM handles batching internally, but chunking prevents very large Python-side submissions.
    for i in range(0, total, batch_size):
        batch = formatted_inputs[i:i + batch_size]
        outputs = llm.generate(batch, sampling_params, lora_request=lora_request)
        # vLLM returns outputs in input order for the given batch.
        preds.extend([o.outputs[0].text.strip() if o.outputs else "" for o in outputs])
        done = min(i + batch_size, total)
        logger.info(f"Evaluation progress: {done}/{total} ({100.0 * done / max(total, 1):.1f}%)")

    return preds


def build_entities_for_re(
    raw_samples: List[Dict],
    model,
    tokenizer,
    model_type: str,
    device: str,
    max_input_length: int,
    max_output_length: int,
    batch_size: int,
    num_beams: int,
    do_sample: bool,
    temperature: float,
    use_gold_entities_for_re: bool = False,
    schema: Optional[Dict[str, object]] = None,
) -> Tuple[List[List[Dict]], Optional[List[str]]]:
    """Return entity lists used as RE input.

    By default this runs the NER model first and uses predicted entities, matching
    pipeline RE evaluation. Set use_gold_entities_for_re=True only for oracle/debug.
    """
    if use_gold_entities_for_re:
        filtered = [filter_re_candidate_entities(s.get("entities", []), s.get("text", "")) for s in raw_samples]
        return filtered, None

    ner_inputs = [format_ner_predict_prompt(s.get("text", ""), schema=schema) for s in raw_samples]
    ner_preds = generate_texts(
        model=model,
        tokenizer=tokenizer,
        inputs=ner_inputs,
        model_type=model_type,
        device=device,
        max_input_length=max_input_length,
        max_output_length=max_output_length,
        batch_size=batch_size,
        num_beams=num_beams,
        do_sample=do_sample,
        temperature=temperature,
    )

    pred_entities = [
        filter_re_candidate_entities(parse_model_output(p, "ner"), s.get("text", ""))
        for p, s in zip(ner_preds, raw_samples)
    ]
    return pred_entities, ner_preds


def build_eval_instances(
    raw_data: List[Dict],
    task_type: str = "mixed",
) -> List[Dict]:
    """Create evaluation instances without using augmentation/rationales."""
    expanded: List[Dict] = []
    for raw_idx, sample in enumerate(raw_data):
        rows = expand_ie_tasks([sample], pipeline_re=False)
        for row in rows:
            item = dict(row)
            item["_raw_idx"] = raw_idx
            expanded.append(item)

    if task_type == "mixed":
        return expanded
    if task_type in {"ner", "re"}:
        return [s for s in expanded if s.get("task_type") == task_type]
    raise ValueError(f"Unknown task_type: {task_type}")


def build_predict_input(
    sample: Dict,
    pipeline_re: bool,
    re_entities: Optional[List[Dict]] = None,
    schema: Optional[Dict[str, object]] = None,
) -> str:
    """Build rationale-free inference input."""
    text = sample.get("text", "")
    task = sample.get("task_type", "ner")

    if task == "re" and pipeline_re:
        return format_re_predict_prompt(text, re_entities or [], schema=schema)

    if task == "ner":
        return format_ner_predict_prompt(text, schema=schema)

    return f"predict_{task}: {text}"


def build_label(sample: Dict, pipeline_re: bool = False) -> str:
    task = sample.get("task_type", "ner")
    _, _, label = build_restricted_gold(sample, task)
    return label


def _shard_slice(items: List[Dict], num_shards: int, shard_index: int) -> List[Dict]:
    if num_shards <= 1:
        return items
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index must be in [0, {num_shards}), got {shard_index}")
    start = len(items) * shard_index // num_shards
    end = len(items) * (shard_index + 1) // num_shards
    return items[start:end]


def _natural_sort_key(path: str):
    base = os.path.basename(path)
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", base)]


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def aggregate_saved_predictions(
    shards_dir: str,
    predictions_pattern: str = "*_predictions_*.json",
) -> Dict[str, Any]:
    pattern = os.path.join(shards_dir, predictions_pattern)
    files = sorted(glob.glob(pattern), key=_natural_sort_key)
    if not files:
        raise FileNotFoundError(f"No shard prediction files matched: {pattern}")

    merged_rows: List[Dict[str, Any]] = []
    merged_ner_stage_preds: List[str] = []
    source_files: List[str] = []

    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        rows = payload.get("predictions") or []
        source_files.append(os.path.basename(file_path))
        for row in rows:
            merged_row = dict(row)
            merged_row["source_file"] = os.path.basename(file_path)
            merged_row["source_idx"] = merged_row.get("idx")
            merged_row["idx"] = len(merged_rows)
            merged_rows.append(merged_row)

        if "ner_stage_predictions" in payload and payload["ner_stage_predictions"] is not None:
            merged_ner_stage_preds.extend(payload["ner_stage_predictions"])

    preds = [row.get("prediction", "") for row in merged_rows]
    labels = [row.get("gold", "") for row in merged_rows]
    task_types = [row.get("task_type", "ner") for row in merged_rows]
    results = compute_metrics_mixed(preds, labels, task_types)

    aggregated = {
        "results": results,
        "predictions": merged_rows,
        "num_prediction_files": len(files),
        "source_files": source_files,
    }
    if merged_ner_stage_preds:
        aggregated["ner_stage_predictions"] = merged_ner_stage_preds
    return aggregated


def evaluate_model(
    model_path: str,
    dataset_path: str,
    task_type: str = "mixed",
    max_input_length: int = 1536,
    max_output_length: int = 512,
    batch_size: int = 8,
    device: str = None,
    pipeline_re: bool = False,
    use_gold_entities_for_re: bool = False,
    model_type: str = "seq2seq",
    dtype: str = "auto",
    device_map: Optional[str] = None,
    base_model_name: Optional[str] = None,
    attn_implementation: Optional[str] = None,
    num_beams: int = 1,
    do_sample: bool = False,
    temperature: float = 1.0,
    save_predictions_path: Optional[str] = None,
    max_samples: Optional[int] = None,
    inference_backend: str = "hf",
    tensor_parallel_size: int = 1,
    lora_path: Optional[str] = None,
    gpu_memory_utilization: float = 0.90,
    num_shards: int = 1,
    shard_index: int = 0,
) -> Dict[str, float]:
    use_vllm = inference_backend == "vllm"
    schema = load_schema()

    model = tokenizer = device = None
    if not use_vllm:
        model, tokenizer, device = load_model_and_tokenizer(
            model_path=model_path,
            model_type=model_type,
            device=device,
            dtype=dtype,
            device_map=device_map,
            base_model_name=base_model_name,
            attn_implementation=attn_implementation,
        )

    logger.info(f"Loading test data from {dataset_path}")
    raw_data = load_jsonl(dataset_path)
    if max_samples is not None and max_samples > 0:
        raw_data = raw_data[:max_samples]
        logger.info(f"Limiting raw samples to {len(raw_data)}")
    if num_shards > 1:
        full_count = len(raw_data)
        raw_data = _shard_slice(raw_data, num_shards=num_shards, shard_index=shard_index)
        logger.info(
            "Using shard %s/%s: %s raw samples selected from %s",
            shard_index,
            num_shards,
            len(raw_data),
            full_count,
        )
    eval_data = build_eval_instances(raw_data, task_type=task_type)
    logger.info(f"Expanded {len(raw_data)} raw samples -> {len(eval_data)} eval instances")

    # For pipeline RE, run NER first and use predicted entities unless explicitly in oracle mode.
    predicted_entities_by_raw_idx: Optional[List[List[Dict]]] = None
    ner_stage_preds: Optional[List[str]] = None
    if pipeline_re:
        logger.info(
            "Pipeline RE enabled: using %s entities for RE input",
            "gold/oracle" if use_gold_entities_for_re else "NER-predicted",
        )
        if use_vllm and not use_gold_entities_for_re:
            ner_inputs = [format_ner_predict_prompt(s.get("text", ""), schema=schema) for s in raw_data]
            ner_stage_preds = generate_texts_vllm(
                model_path=model_path,
                inputs=ner_inputs,
                max_input_length=max_input_length,
                max_output_length=max_output_length,
                batch_size=batch_size,
                dtype=dtype,
                tensor_parallel_size=tensor_parallel_size,
                base_model_name=base_model_name,
                lora_path=lora_path,
                gpu_memory_utilization=gpu_memory_utilization,
                chat_template=True,
                temperature=0.0 if not do_sample else temperature,
            )
            predicted_entities_by_raw_idx = [
                filter_re_candidate_entities(parse_model_output(p, "ner"), s.get("text", ""))
                for p, s in zip(ner_stage_preds, raw_data)
            ]
        else:
            predicted_entities_by_raw_idx, ner_stage_preds = build_entities_for_re(
                raw_samples=raw_data,
                model=model,
                tokenizer=tokenizer,
                model_type=model_type,
                device=device,
                max_input_length=max_input_length,
                max_output_length=max_output_length,
                batch_size=batch_size,
                num_beams=num_beams,
                do_sample=do_sample,
                temperature=temperature,
                use_gold_entities_for_re=use_gold_entities_for_re,
                schema=schema,
            )

    # Map raw text to predicted entities. This avoids depending on expand_ie_tasks internals.
    text_to_pred_entities: Dict[str, List[Dict]] = {}
    if predicted_entities_by_raw_idx is not None:
        for raw_sample, ents in zip(raw_data, predicted_entities_by_raw_idx):
            text_to_pred_entities[_normalize_text(raw_sample.get("text", ""))] = ents

    inputs: List[str] = []
    labels: List[str] = []
    task_types: List[str] = []

    for sample in eval_data:
        ents_for_re = None
        if sample.get("task_type") == "re" and pipeline_re:
            raw_idx = int(sample.get("_raw_idx", -1))
            if predicted_entities_by_raw_idx is not None and 0 <= raw_idx < len(predicted_entities_by_raw_idx):
                ents_for_re = predicted_entities_by_raw_idx[raw_idx]
            else:
                ents_for_re = []
        inputs.append(build_predict_input(sample, pipeline_re=pipeline_re, re_entities=ents_for_re, schema=schema))
        labels.append(build_label(sample, pipeline_re=pipeline_re))
        task_types.append(sample.get("task_type", "ner"))

    logger.info(f"Evaluating {len(inputs)} instances; task_type={task_type}; pipeline_re={pipeline_re}")

    if use_vllm:
        logger.info("Using vLLM backend for generation")
        preds_raw = generate_texts_vllm(
            model_path=model_path,
            inputs=inputs,
            max_input_length=max_input_length,
            max_output_length=max_output_length,
            batch_size=batch_size,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            base_model_name=base_model_name,
            lora_path=lora_path,
            gpu_memory_utilization=gpu_memory_utilization,
            chat_template=True,
            temperature=0.0 if not do_sample else temperature,
        )
    else:
        preds_raw = generate_texts(
            model=model,
            tokenizer=tokenizer,
            inputs=inputs,
            model_type=model_type,
            device=device,
            max_input_length=max_input_length,
            max_output_length=max_output_length,
            batch_size=batch_size,
            num_beams=num_beams,
            do_sample=do_sample,
            temperature=temperature,
        )

    preds: List[str] = []
    pred_structs: List[Optional[List[Dict[str, Any]]]] = []
    for sample, pred in zip(eval_data, preds_raw):
        task = sample.get("task_type", "ner")
        if task == "re":
            candidates = None
            if pipeline_re:
                raw_idx = int(sample.get("_raw_idx", -1))
                if predicted_entities_by_raw_idx is not None and 0 <= raw_idx < len(predicted_entities_by_raw_idx):
                    candidates = predicted_entities_by_raw_idx[raw_idx]
                else:
                    candidates = []
            parsed = sanitize_re_predictions(parse_model_output(pred, "re"), candidates)
            preds.append(linearize_relations(parsed))
            pred_structs.append(parsed)
        else:
            parsed = filter_re_candidate_entities(parse_model_output(pred, "ner"), sample.get("text", ""))
            preds.append(linearize_entities(parsed))
            pred_structs.append(parsed)

    results = compute_metrics_mixed(preds, labels, task_types)
    logger.info(f"Results: {results}")

    if save_predictions_path:
        rows = []
        for i, (sample, inp, pred, gold, task, pred_struct) in enumerate(zip(eval_data, inputs, preds, labels, task_types, pred_structs)):
            text = sample.get("text", "")
            gold_entities, gold_relations, _ = build_restricted_gold(sample, task)
            ents_for_re = None
            if task == "re" and pipeline_re:
                raw_idx = int(sample.get("_raw_idx", -1))
                if predicted_entities_by_raw_idx is not None and 0 <= raw_idx < len(predicted_entities_by_raw_idx):
                    ents_for_re = predicted_entities_by_raw_idx[raw_idx]
                    ents_for_re = _attach_entity_offsets(ents_for_re, text)
                else:
                    ents_for_re = []

            gold_entities_with_offsets = _attach_entity_offsets(gold_entities, text)
            gold_relations_with_offsets = _attach_relation_offsets(gold_relations, text, entities_with_offsets=gold_entities_with_offsets)
            parsed_prediction = pred_struct if task == "re" and pred_struct is not None else parse_model_output(pred, task)
            parsed_prediction_with_offsets = (
                _attach_relation_offsets(parsed_prediction, text, entities_with_offsets=ents_for_re)
                if task == "re"
                else parse_with_offsets(pred, task, text, entities_for_re=ents_for_re)
            )

            rows.append({
                "idx": i,
                "task_type": task,
                "text": text,
                "input": inp,
                "prediction": pred,
                "gold": gold,
                "parsed_prediction": parsed_prediction,
                "parsed_prediction_with_offsets": parsed_prediction_with_offsets,
                "parsed_gold": gold_entities if task == "ner" else gold_relations,
                "parsed_gold_with_offsets": gold_entities_with_offsets if task == "ner" else gold_relations_with_offsets,
                "entities_used_for_re": ents_for_re if task == "re" and pipeline_re else None,
            })
        payload = {
            "results": results,
            "predictions": rows,
        }
        if ner_stage_preds is not None:
            payload["ner_stage_predictions"] = ner_stage_preds
        _write_json(save_predictions_path, payload)
        logger.info(f"Predictions saved to {save_predictions_path}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--task_type", type=str, default="mixed", choices=["ner", "re", "mixed"])
    parser.add_argument("--max_input_length", type=int, default=1536)
    parser.add_argument("--max_output_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--save_predictions_path", type=str, default=None)
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Split raw dataset into N shards and evaluate only the selected shard.")
    parser.add_argument("--shard_index", type=int, default=0,
                        help="0-based shard index used with --num_shards.")
    parser.add_argument("--aggregate_shards_dir", type=str, default=None,
                        help="Directory containing saved shard prediction JSON files to aggregate.")
    parser.add_argument("--aggregate_predictions_pattern", type=str, default="*_predictions_*.json",
                        help="Glob pattern for shard prediction JSON files inside --aggregate_shards_dir.")

    parser.add_argument("--pipeline_re", action="store_true",
                        help="Use pipeline mode for RE: input includes entities.")
    parser.add_argument("--use_gold_entities_for_re", action="store_true",
                        help="Oracle/debug only. By default pipeline RE uses NER-predicted entities.")
    parser.add_argument("--model_type", type=str, default="seq2seq", choices=["seq2seq", "causal"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"])
    parser.add_argument("--device_map", type=str, default=None,
                        help="Optional HF device_map, e.g. 'auto', for large-model evaluation.")
    parser.add_argument("--base_model_name", type=str, default=None,
                        help="Override base model path when model_path is a LoRA adapter.")
    parser.add_argument("--attn_implementation", type=str, default=None)

    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--do_sample", type=_str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_samples", type=int, default=None)

    parser.add_argument("--inference_backend", type=str, default="hf", choices=["hf", "vllm"],
                        help="Inference backend: hf uses transformers.generate; vllm uses vLLM offline batched generation.")
    parser.add_argument("--tensor_parallel_size", type=int, default=1,
                        help="vLLM tensor parallel size.")
    parser.add_argument("--lora_path", type=str, default=None,
                        help="Optional LoRA adapter path for vLLM. If omitted and model_path is an adapter, model_path is used.")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90,
                        help="vLLM GPU memory utilization.")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if args.aggregate_shards_dir:
        aggregated = aggregate_saved_predictions(
            shards_dir=args.aggregate_shards_dir,
            predictions_pattern=args.aggregate_predictions_pattern,
        )
        logger.info(f"Aggregated results: {aggregated['results']}")
        if args.save_predictions_path:
            _write_json(args.save_predictions_path, aggregated)
            logger.info(f"Aggregated predictions saved to {args.save_predictions_path}")
        if args.output_path:
            _write_json(args.output_path, aggregated["results"])
            logger.info(f"Aggregated results saved to {args.output_path}")
        return

    results = evaluate_model(
        model_path=args.model_path,
        dataset_path=args.dataset_path,
        task_type=args.task_type,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length,
        batch_size=args.batch_size,
        device=args.device,
        pipeline_re=args.pipeline_re,
        use_gold_entities_for_re=args.use_gold_entities_for_re,
        model_type=args.model_type,
        dtype=args.dtype,
        device_map=args.device_map,
        base_model_name=args.base_model_name,
        attn_implementation=args.attn_implementation,
        num_beams=args.num_beams,
        do_sample=args.do_sample,
        temperature=args.temperature,
        save_predictions_path=args.save_predictions_path,
        max_samples=args.max_samples,
        inference_backend=args.inference_backend,
        tensor_parallel_size=args.tensor_parallel_size,
        lora_path=args.lora_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )

    if args.output_path:
        _write_json(args.output_path, results)
        logger.info(f"Results saved to {args.output_path}")


if __name__ == "__main__":
    main()
