import os
import random
import logging
import numpy as np
import torch
from typing import List, Dict, Tuple


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rank() -> int:
    try:
        return int(os.environ.get("RANK", "0"))
    except Exception:
        return 0


class _RankFilter(logging.Filter):
    def filter(self, record):
        record.rank = _rank()
        return True


def setup_logging(log_dir: str = None, level=logging.INFO):
    """Set up logging once, with rank-aware formatting.

    Rank 0 writes train.log. Other ranks log to stderr only at WARNING+ to avoid
    duplicated multi-GPU logs.
    """
    root = logging.getLogger()

    # Avoid duplicate handlers if setup_logging is called more than once.
    for h in list(root.handlers):
        root.removeHandler(h)

    rank = _rank()
    effective_level = level if rank == 0 else logging.WARNING
    fmt = "%(asctime)s - rank=%(rank)s - %(levelname)s - %(message)s"

    handlers = [logging.StreamHandler()]
    if log_dir and rank == 0:
        os.makedirs(log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(log_dir, "train.log"), encoding="utf-8"))

    for handler in handlers:
        handler.addFilter(_RankFilter())
        handler.setFormatter(logging.Formatter(fmt))

    root.setLevel(effective_level)
    for handler in handlers:
        root.addHandler(handler)


def _norm_text(text) -> str:
    return str(text or "").strip().lower()


def _norm_label(text) -> str:
    return str(text or "").strip().upper()


def entity_to_tuple(e: Dict, sample_id: int = 0) -> Tuple:
    return (sample_id, _norm_text(e.get("text", "")), _norm_label(e.get("label", "")))


def relation_to_tuple(r: Dict, sample_id: int = 0) -> Tuple:
    return (
        sample_id,
        _norm_text(r.get("head", "")),
        _norm_label(r.get("head_type", "")),
        _norm_label(r.get("label", "")),
        _norm_text(r.get("tail", "")),
        _norm_label(r.get("tail_type", "")),
    )


def _valid_tuple(t: Tuple) -> bool:
    # sample_id + at least non-empty main fields
    return all(x != "" for x in t[1:])


def compute_span_f1(preds: List[Dict], golds: List[Dict], task_type: str = "ner",
                    sample_ids: List[int] = None,
                    pred_sample_ids: List[int] = None,
                    gold_sample_ids: List[int] = None) -> Dict[str, float]:
    """Compute micro-F1 with per-sample identity.

    pred_sample_ids/gold_sample_ids prevent same text from different samples
    being incorrectly matched.
    """
    p_sids = pred_sample_ids if pred_sample_ids is not None else (
        sample_ids[:len(preds)] if sample_ids is not None else list(range(len(preds)))
    )
    g_sids = gold_sample_ids if gold_sample_ids is not None else (
        sample_ids[:len(golds)] if sample_ids is not None else list(range(len(golds)))
    )

    if task_type == "ner":
        pred_set = {entity_to_tuple(e, sid) for e, sid in zip(preds, p_sids)}
        gold_set = {entity_to_tuple(e, sid) for e, sid in zip(golds, g_sids)}
    else:
        pred_set = {relation_to_tuple(r, sid) for r, sid in zip(preds, p_sids)}
        gold_set = {relation_to_tuple(r, sid) for r, sid in zip(golds, g_sids)}

    pred_set = {t for t in pred_set if _valid_tuple(t)}
    gold_set = {t for t in gold_set if _valid_tuple(t)}

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def compute_entity_type_f1(preds: List[Dict], golds: List[Dict],
                           pred_sample_ids: List[int] = None,
                           gold_sample_ids: List[int] = None) -> Dict[str, Dict[str, float]]:
    types = sorted({_norm_label(e.get("label", "")) for e in preds + golds if _norm_label(e.get("label", ""))})
    results = {}
    for t in types:
        p_indices = [i for i, e in enumerate(preds) if _norm_label(e.get("label", "")) == t]
        g_indices = [i for i, e in enumerate(golds) if _norm_label(e.get("label", "")) == t]
        p = [preds[i] for i in p_indices]
        g = [golds[i] for i in g_indices]
        p_sids = [pred_sample_ids[i] for i in p_indices] if pred_sample_ids is not None else None
        g_sids = [gold_sample_ids[i] for i in g_indices] if gold_sample_ids is not None else None
        results[t] = compute_span_f1(p, g, "ner", pred_sample_ids=p_sids, gold_sample_ids=g_sids)
    return results


def compute_relation_type_f1(preds: List[Dict], golds: List[Dict],
                             pred_sample_ids: List[int] = None,
                             gold_sample_ids: List[int] = None) -> Dict[str, Dict[str, float]]:
    types = sorted({_norm_label(r.get("label", "")) for r in preds + golds if _norm_label(r.get("label", ""))})
    results = {}
    for t in types:
        p_indices = [i for i, r in enumerate(preds) if _norm_label(r.get("label", "")) == t]
        g_indices = [i for i, r in enumerate(golds) if _norm_label(r.get("label", "")) == t]
        p = [preds[i] for i in p_indices]
        g = [golds[i] for i in g_indices]
        p_sids = [pred_sample_ids[i] for i in p_indices] if pred_sample_ids is not None else None
        g_sids = [gold_sample_ids[i] for i in g_indices] if gold_sample_ids is not None else None
        results[t] = compute_span_f1(p, g, "re", pred_sample_ids=p_sids, gold_sample_ids=g_sids)
    return results
