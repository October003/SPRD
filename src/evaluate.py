import os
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
)
from metrics import parse_model_output, compute_metrics_mixed

logger = logging.getLogger(__name__)


def _normalize_text(text: str) -> str:
    import re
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


def format_ner_predict_prompt(text: str) -> str:
    return (
        f"predict_ner: {text}\n"
        "Output only entities.\n"
        "Copy each entity text exactly from the input text.\n"
        "Entity text must match the original characters exactly, including uppercase and lowercase letters.\n"
        "Do not lowercase, shorten, paraphrase, merge, or repeat entities.\n"
        "List each entity at most once.\n"
        "Use only these entity labels: BM, CROP, GENE, TRT.\n"
        "BM means method or analysis. TRT means trait, content, compound, pigment, or phenotype. CROP means plant material, variety, or sample. GENE means gene or gene full name.\n"
        "Do not label compounds or traits as BM. Do not label crop material as TRT.\n"
        "Do not output MESH, GST, ABS, BIS, VAR, QUALITY, or any other label.\n"
        "Format: [E] entity_text [T] entity_type\n"
        "Wrong: [E] genome-wide association analysis [T] BM\n"
        "Wrong: [E] sipsy1 [T] GENE\n"
        "Wrong: [E] foxtail millet [T] CROP\n"
        "Wrong: [E] yellow pigmentation [T] TRT\n"
        "Wrong: [E] lutein [T] BM\n"
        "Wrong: [E] zeaxanthin [T] BM\n"
        "Wrong: [E] mature foxtail millet kernels [T] TRT\n"
        "Wrong: [E] lutein [T] TRT [E] lutein [T] TRT\n"
        "Correct: [E] Genome-wide association analysis [T] BM\n"
        "Correct: [E] SiPSY1 [T] GENE\n"
        "Correct: [E] mature foxtail millet kernels [T] CROP\n"
        "Correct: [E] yellow pigment content [T] TRT\n"
        "Correct: [E] lutein [T] TRT\n"
        "Correct: [E] zeaxanthin [T] TRT\n"
        "Output:"
    )



def format_re_predict_prompt(text: str, entities) -> str:
    entity_block = linearize_entities(entities or []) or "None"
    return (
        f"predict_re: {text}\n"
        f"Candidates: {entity_block}\n"
        "Output only relation triples.\n"
        "Copy head text, head type, tail text, and tail type exactly from Candidates.\n"
        "If a text span or entity type is not in Candidates, do not output it.\n"
        "Not every candidate participates in a relation; do not create triples for unrelated candidates.\n"
        "Every triple must start with [H].\n"
        "Use only these relation labels: AFF, CON, HAS, USE.\n"
        "Format: [H] head_text [T] head_type [R] relation_type [O] tail_text [T] tail_type\n"
        "Wrong: [SiPSY1] gene [R] member_of [Yellow pigmentation trait]\n"
        "Wrong: [SiPSY1] GENE [R] AFF [O] lutein [T] TRT\n"
        "Wrong: [H] SiPSY1 [T] GENE [R] AFF [O] Genome-wide association analysis [T] BM\n"
        "Wrong: [H] SiPSY1 [T] GENE [R] AFF [O] yellow pigmentation of mature foxtail millet kernels [T] QUALITY\n"
        "Correct: [H] SiPSY1 [T] GENE [R] AFF [O] lutein [T] TRT\n"
        "Correct: [H] Genome-wide association analysis [T] BM [R] USE [O] lutein [T] TRT\n"
        "Do not output [M], [G], [C], [HEAD], [RELATION], CONTRIBUTOR, member_of, QUALITY, explanations, or any other format.\n"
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
) -> Tuple[List[List[Dict]], Optional[List[str]]]:
    """Return entity lists used as RE input.

    By default this runs the NER model first and uses predicted entities, matching
    pipeline RE evaluation. Set use_gold_entities_for_re=True only for oracle/debug.
    """
    if use_gold_entities_for_re:
        return [s.get("entities", []) for s in raw_samples], None

    ner_inputs = [format_ner_predict_prompt(s.get("text", "")) for s in raw_samples]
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

    pred_entities = [parse_model_output(p, "ner") for p in ner_preds]
    return pred_entities, ner_preds


def build_eval_instances(
    raw_data: List[Dict],
    task_type: str = "mixed",
) -> List[Dict]:
    """Create evaluation instances without using augmentation/rationales."""
    expanded = expand_ie_tasks(raw_data, pipeline_re=False)

    if task_type == "mixed":
        return expanded
    if task_type in {"ner", "re"}:
        return [s for s in expanded if s.get("task_type") == task_type]
    raise ValueError(f"Unknown task_type: {task_type}")


def build_predict_input(
    sample: Dict,
    pipeline_re: bool,
    re_entities: Optional[List[Dict]] = None,
) -> str:
    """Build rationale-free inference input."""
    text = sample.get("text", "")
    task = sample.get("task_type", "ner")

    if task == "re" and pipeline_re:
        return format_re_predict_prompt(text, re_entities or [])

    if task == "ner":
        return format_ner_predict_prompt(text)

    return f"predict_{task}: {text}"


def build_label(sample: Dict, pipeline_re: bool = False) -> str:
    task = sample.get("task_type", "ner")
    if task == "ner":
        return linearize_entities(sample.get("entities", []))
    if task == "re":
        return linearize_relations(sample.get("relations", []))
    return linearize_sample(sample)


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
) -> Dict[str, float]:
    use_vllm = inference_backend == "vllm"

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
            ner_inputs = [format_ner_predict_prompt(s.get("text", "")) for s in raw_data]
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
            predicted_entities_by_raw_idx = [parse_model_output(p, "ner") for p in ner_stage_preds]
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
            ents_for_re = text_to_pred_entities.get(_normalize_text(sample.get("text", "")), [])
        inputs.append(build_predict_input(sample, pipeline_re=pipeline_re, re_entities=ents_for_re))
        labels.append(build_label(sample, pipeline_re=pipeline_re))
        task_types.append(sample.get("task_type", "ner"))

    logger.info(f"Evaluating {len(inputs)} instances; task_type={task_type}; pipeline_re={pipeline_re}")

    if use_vllm:
        logger.info("Using vLLM backend for generation")
        preds = generate_texts_vllm(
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
        preds = generate_texts(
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

    results = compute_metrics_mixed(preds, labels, task_types)
    logger.info(f"Results: {results}")

    if save_predictions_path:
        os.makedirs(os.path.dirname(save_predictions_path) or ".", exist_ok=True)
        rows = []
        for i, (sample, inp, pred, gold, task) in enumerate(zip(eval_data, inputs, preds, labels, task_types)):
            text = sample.get("text", "")
            ents_for_re = None
            if task == "re" and pipeline_re:
                ents_for_re = text_to_pred_entities.get(_normalize_text(text), [])
                ents_for_re = _attach_entity_offsets(ents_for_re, text)

            rows.append({
                "idx": i,
                "task_type": task,
                "text": text,
                "input": inp,
                "prediction": pred,
                "gold": gold,
                "parsed_prediction": parse_model_output(pred, task),
                "parsed_prediction_with_offsets": parse_with_offsets(pred, task, text, entities_for_re=ents_for_re),
                "parsed_gold": parse_model_output(gold, task),
                "parsed_gold_with_offsets": parse_with_offsets(gold, task, text, entities_for_re=sample.get("entities", [])),
                "entities_used_for_re": ents_for_re if task == "re" and pipeline_re else None,
            })
        payload = {
            "results": results,
            "predictions": rows,
        }
        if ner_stage_preds is not None:
            payload["ner_stage_predictions"] = ner_stage_preds
        with open(save_predictions_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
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
    )

    if args.output_path:
        os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
        with open(args.output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"Results saved to {args.output_path}")


if __name__ == "__main__":
    main()
