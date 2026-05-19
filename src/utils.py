import random
import logging
import numpy as np
import torch
from typing import List, Dict, Set, Tuple


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(log_dir: str = None, level=logging.INFO):
    fmt = "%(asctime)s - %(levelname)s - %(message)s"
    handlers = [logging.StreamHandler()]
    if log_dir:
        import os
        os.makedirs(log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(log_dir, "train.log")))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)


def entity_to_tuple(e: Dict, sample_id: int = 0) -> Tuple:
    return (sample_id, e["text"].strip().lower(), e["label"].strip().upper())


def relation_to_tuple(r: Dict, sample_id: int = 0) -> Tuple:
    return (
        sample_id,
        r["head"].strip().lower(),
        r["head_type"].strip().upper(),
        r["label"].strip().upper(),
        r["tail"].strip().lower(),
        r["tail_type"].strip().upper(),
    )


def compute_span_f1(preds: List[Dict], golds: List[Dict], task_type: str = "ner",
                    sample_ids: List[int] = None) -> Dict[str, float]:
    """Compute micro-F1 with per-sample identity to avoid merging duplicates.

    Args:
        sample_ids: Optional list of sample indices. If provided, each entity/relation
                    is tagged with its sample_id so the same span in different samples
                    is counted separately.
    """
    if sample_ids is None:
        sample_ids = list(range(len(preds)))

    if task_type == "ner":
        pred_set = {entity_to_tuple(e, sid) for e, sid in zip(preds, sample_ids)}
        gold_set = {entity_to_tuple(e, sid) for e, sid in zip(golds, sample_ids)}
    else:
        pred_set = {relation_to_tuple(r, sid) for r, sid in zip(preds, sample_ids)}
        gold_set = {relation_to_tuple(r, sid) for r, sid in zip(golds, sample_ids)}

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def compute_entity_type_f1(preds: List[Dict], golds: List[Dict]) -> Dict[str, Dict[str, float]]:
    types = set(e["label"] for e in golds)
    results = {}
    for t in types:
        p = [e for e in preds if e["label"] == t]
        g = [e for e in golds if e["label"] == t]
        results[t] = compute_span_f1(p, g, "ner")
    return results


def compute_relation_type_f1(preds: List[Dict], golds: List[Dict]) -> Dict[str, Dict[str, float]]:
    types = set(r["label"] for r in golds)
    results = {}
    for t in types:
        p = [r for r in preds if r["label"] == t]
        g = [r for r in golds if r["label"] == t]
        results[t] = compute_span_f1(p, g, "re")
    return results
