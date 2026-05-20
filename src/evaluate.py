import os
import json
import argparse
import logging
from typing import List, Dict

import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoTokenizer

from data_loader import load_jsonl, linearize_sample, linearize_entities, linearize_relations, expand_ie_tasks
from metrics import parse_model_output, compute_metrics_ner, compute_metrics_re, compute_metrics_mixed

logger = logging.getLogger(__name__)


def evaluate_model(
    model_path: str,
    dataset_path: str,
    task_type: str = "ner",
    max_input_length: int = 512,
    max_output_length: int = 256,
    batch_size: int = 16,
    device: str = None,
    pipeline_re: bool = False,
    model_type: str = "seq2seq",
) -> Dict[str, float]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    is_causal = model_type == "causal"

    logger.info(f"Loading model from {model_path} (model_type={model_type})")

    # Detect LoRA adapter
    is_lora = os.path.exists(os.path.join(model_path, "adapter_config.json"))

    if is_lora:
        from peft import PeftConfig, PeftModel
        peft_cfg = PeftConfig.from_pretrained(model_path)
        base_model_name = peft_cfg.base_model_name_or_path
        logger.info(f"Detected LoRA adapter, loading base model: {base_model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        if is_causal:
            base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
        else:
            base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name)
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.to(device)
    else:
        config = AutoConfig.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        if is_causal:
            model = AutoModelForCausalLM.from_pretrained(model_path, config=config).to(device)
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(model_path, config=config).to(device)

    if is_causal:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    model.eval()

    # Detect chat template for CausalLM
    has_chat_template = False
    if is_causal:
        try:
            tokenizer.apply_chat_template([{"role": "user", "content": "test"}], tokenize=False)
            has_chat_template = True
        except Exception:
            pass

    logger.info(f"Loading test data from {dataset_path}")
    raw_data = load_jsonl(dataset_path)

    # Expand samples: each sample with entities → NER, with relations → RE
    data = expand_ie_tasks(raw_data, pipeline_re=pipeline_re)
    logger.info(f"Expanded {len(raw_data)} raw samples → {len(data)} evaluation instances")

    all_preds = []
    all_labels = []
    all_task_types = []

    logger.info(f"Evaluating {len(data)} samples (pipeline_re={pipeline_re})")
    for i in range(0, len(data), batch_size):
        batch = data[i : i + batch_size]
        texts = [s["text"] for s in batch]
        task_types = [s["task_type"] for s in batch]

        # Create inputs with task prefix
        if pipeline_re:
            inputs = []
            for text, t, sample in zip(texts, task_types, batch):
                if t == "re" and sample.get("entities"):
                    # Pipeline RE: include gold entities in input
                    entity_str = " ".join([f"[E] {e['text']} [T] {e['label']}" for e in sample["entities"]])
                    inputs.append(f"predict_re: {text} [SEP] {entity_str}")
                else:
                    inputs.append(f"predict_{t}: {text}")
        else:
            inputs = [f"predict_{t}: {text}" for text, t in zip(texts, task_types)]

        # Apply chat template for CausalLM instruct models
        if is_causal and has_chat_template:
            formatted_inputs = []
            for inp in inputs:
                messages = [{"role": "user", "content": inp}]
                try:
                    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    formatted_inputs.append(formatted)
                except Exception:
                    formatted_inputs.append(inp)
            inputs = formatted_inputs

        encodings = tokenizer(inputs, max_length=max_input_length, truncation=True, padding=True, return_tensors="pt").to(device)

        with torch.no_grad():
            if is_causal:
                outputs = model.generate(
                    **encodings,
                    max_new_tokens=max_output_length,
                    num_beams=4,
                    early_stopping=True,
                )
                # For CausalLM, remove input tokens from output
                input_len = encodings["input_ids"].shape[1]
                outputs = outputs[:, input_len:]
            else:
                outputs = model.generate(
                    **encodings,
                    max_length=max_output_length,
                    num_beams=4,
                    early_stopping=True,
                )

        decoded_preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        # Generate task-specific labels
        decoded_labels = []
        for sample in batch:
            t = sample["task_type"]
            if t == "ner":
                decoded_labels.append(linearize_entities(sample.get("entities", [])))
            elif t == "re":
                if pipeline_re and sample.get("entities"):
                    rel_str = " ".join([f"[H] {r['head']} [T] {r['head_type']} [R] {r['label']} [O] {r['tail']} [T] {r['tail_type']}" for r in sample.get("relations", [])])
                    decoded_labels.append(rel_str)
                else:
                    decoded_labels.append(linearize_relations(sample.get("relations", [])))
            else:
                decoded_labels.append(linearize_sample(sample))

        all_preds.extend(decoded_preds)
        all_labels.extend(decoded_labels)
        all_task_types.extend(task_types)

    # Compute metrics
    results = compute_metrics_mixed(all_preds, all_labels, all_task_types)

    logger.info(f"Results: {results}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--task_type", type=str, default="ner", choices=["ner", "re", "mixed"])
    parser.add_argument("--max_input_length", type=int, default=512)
    parser.add_argument("--max_output_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--pipeline_re", action="store_true", help="Use pipeline mode for RE (entities in input)")
    parser.add_argument("--model_type", type=str, default="seq2seq", choices=["seq2seq", "causal"],
                        help="Model type: seq2seq (T5) or causal (LLaMA/Qwen)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    results = evaluate_model(
        model_path=args.model_path,
        dataset_path=args.dataset_path,
        task_type=args.task_type,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length,
        batch_size=args.batch_size,
        pipeline_re=args.pipeline_re,
        model_type=args.model_type,
    )

    if args.output_path:
        os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
        with open(args.output_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.output_path}")


if __name__ == "__main__":
    main()
