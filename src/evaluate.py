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
    for i in range(0, len(inputs), batch_size):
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

    ner_inputs = [f"predict_ner: {s.get('text', '')}" for s in raw_samples]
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
        ents = re_entities or []
        entity_str = " ".join(f"[E] {e.get('text', '')} [T] {e.get('label', '')}" for e in ents)
        return f"predict_re: {text} [SEP] {entity_str}".strip()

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
) -> Dict[str, float]:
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
            rows.append({
                "idx": i,
                "task_type": task,
                "text": sample.get("text", ""),
                "input": inp,
                "prediction": pred,
                "gold": gold,
                "parsed_prediction": parse_model_output(pred, task),
                "parsed_gold": parse_model_output(gold, task),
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
    )

    if args.output_path:
        os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
        with open(args.output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"Results saved to {args.output_path}")


if __name__ == "__main__":
    main()
