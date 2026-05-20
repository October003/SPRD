import logging
import re
from typing import Dict, List, Tuple

import numpy as np

from data_loader import parse_entities, parse_relations
from utils import compute_span_f1, compute_entity_type_f1, compute_relation_type_f1

logger = logging.getLogger(__name__)


def parse_model_output(text: str, task_type: str):
    """Parse model-generated linearized output back to structured format."""
    # Clean up common model artifacts
    text = text.strip()
    # Remove any text before the first tag
    for tag in ["[E]", "[H]", "[TR]"]:
        idx = text.find(tag)
        if idx > 0:
            text = text[idx:]
            break

    if task_type == "ner":
        return parse_entities(text)
    else:
        return parse_relations(text)


def compute_metrics_ner(preds: List[str], labels: List[str]) -> Dict[str, float]:
    all_preds = []
    all_golds = []
    pred_sids = []
    gold_sids = []
    for i, (p, g) in enumerate(zip(preds, labels)):
        parsed_p = parse_model_output(p, "ner")
        parsed_g = parse_model_output(g, "ner")
        all_preds.extend(parsed_p)
        all_golds.extend(parsed_g)
        pred_sids.extend([i] * len(parsed_p))
        gold_sids.extend([i] * len(parsed_g))
    results = compute_span_f1(all_preds, all_golds, "ner", pred_sample_ids=pred_sids, gold_sample_ids=gold_sids)
    # Per-entity-type metrics
    type_metrics = compute_entity_type_f1(all_preds, all_golds, pred_sample_ids=pred_sids, gold_sample_ids=gold_sids)
    for ent_type, metrics in type_metrics.items():
        results[f"type_{ent_type}_f1"] = metrics["f1"]
        results[f"type_{ent_type}_precision"] = metrics["precision"]
        results[f"type_{ent_type}_recall"] = metrics["recall"]
    return results


def compute_metrics_re(preds: List[str], labels: List[str]) -> Dict[str, float]:
    all_preds = []
    all_golds = []
    pred_sids = []
    gold_sids = []
    for i, (p, g) in enumerate(zip(preds, labels)):
        parsed_p = parse_model_output(p, "re")
        parsed_g = parse_model_output(g, "re")
        all_preds.extend(parsed_p)
        all_golds.extend(parsed_g)
        pred_sids.extend([i] * len(parsed_p))
        gold_sids.extend([i] * len(parsed_g))
    results = compute_span_f1(all_preds, all_golds, "re", pred_sample_ids=pred_sids, gold_sample_ids=gold_sids)
    # Per-relation-type metrics
    type_metrics = compute_relation_type_f1(all_preds, all_golds, pred_sample_ids=pred_sids, gold_sample_ids=gold_sids)
    for rel_type, metrics in type_metrics.items():
        results[f"type_{rel_type}_f1"] = metrics["f1"]
        results[f"type_{rel_type}_precision"] = metrics["precision"]
        results[f"type_{rel_type}_recall"] = metrics["recall"]
    return results


def compute_metrics_mixed(preds: List[str], labels: List[str], task_types: List[str]) -> Dict[str, float]:
    ner_preds, ner_labels = [], []
    re_preds, re_labels = [], []
    for p, g, t in zip(preds, labels, task_types):
        if t == "ner":
            ner_preds.append(p)
            ner_labels.append(g)
        else:
            re_preds.append(p)
            re_labels.append(g)

    results = {}
    if ner_preds:
        results.update({f"ner_{k}": v for k, v in compute_metrics_ner(ner_preds, ner_labels).items()})
    if re_preds:
        results.update({f"re_{k}": v for k, v in compute_metrics_re(re_preds, re_labels).items()})

    # 只用任务级 F1 计算平均，不包含子类型 F1
    task_f1s = [v for k, v in results.items() if k in ("ner_f1", "re_f1")]
    results["avg_f1"] = sum(task_f1s) / len(task_f1s) if task_f1s else 0.0
    return results


def build_compute_metrics(tokenizer, task_type: str, task_types: List[str] = None):
    """Build a compute_metrics function compatible with HuggingFace Seq2SeqTrainer.

    Args:
        task_type: "ner", "re", or "mixed"
        task_types: List of task types for each sample (required for mixed mode)
    """
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        preds = np.asarray(preds)
        labels = np.asarray(labels)

        if preds.ndim == 3:
            preds = preds.argmax(axis=-1)
        if labels.ndim == 3:
            labels = labels.argmax(axis=-1)
        if preds.ndim == 1:
            preds = preds[None, :]
        if labels.ndim == 1:
            labels = labels[None, :]

        vocab_size = len(tokenizer)
        preds = preds.astype(np.int64)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id).astype(np.int64)

        preds = np.where((preds < 0) | (preds >= vocab_size), tokenizer.pad_token_id, preds)
        labels = np.where((labels < 0) | (labels >= vocab_size), tokenizer.pad_token_id, labels)

        decoded_preds = tokenizer.batch_decode(preds.tolist(), skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels.tolist(), skip_special_tokens=True)

        if task_type == "ner":
            return compute_metrics_ner(decoded_preds, decoded_labels)
        elif task_type == "re":
            return compute_metrics_re(decoded_preds, decoded_labels)
        elif task_type == "mixed" and task_types is not None:
            return compute_metrics_mixed(decoded_preds, decoded_labels, task_types)
        else:
            # Fallback: try to infer task type from output format
            inferred_types = []
            for pred in decoded_preds:
                if "[H]" in pred and "[R]" in pred:
                    inferred_types.append("re")
                else:
                    inferred_types.append("ner")
            return compute_metrics_mixed(decoded_preds, decoded_labels, inferred_types)

    return compute_metrics
