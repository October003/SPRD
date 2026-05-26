import logging
import re
from typing import Dict, List, Tuple, Any

import numpy as np

from data_loader import parse_entities, parse_relations, filter_entities_to_restricted_schema, filter_relations_to_restricted_schema
from utils import compute_span_f1, compute_entity_type_f1, compute_relation_type_f1

logger = logging.getLogger(__name__)


ENTITY_LABEL_ALIASES = {
    "ABIOTIC STRESS": "ABS",
    "ABIOTIC_STRESS": "ABS",
    "NON-BIOLOGICAL TREATMENT": "ABS",
    "ENVIRONMENTAL STRESS": "ABS",
    "BIOTIC STRESS": "BIS",
    "BIOLOGICAL PRESSURE": "BIS",
    "PATHOGEN": "BIS",
    "PEST": "BIS",
    "DISEASE": "BIS",
    "BREEDING": "BM",
    "EXPERIMENTAL": "BM",
    "STATISTICAL": "BM",
    "GENETIC": "BM",
    "MAPPING": "BM",
    "ANALYSIS METHOD": "BM",
    "ANALYSIS_METHOD": "BM",
    "BREEDING METHOD": "BM",
    "CHROMOSOME": "CHR",
    "LINKAGE GROUP": "CHR",
    "PHYSICAL/GENETIC REGION": "CHR",
    "LOCUS LOCATION": "CHR",
    "CROP SPECIES": "CROP",
    "CROP CATEGORY": "CROP",
    "CROP SPECIES OR CROP CATEGORY": "CROP",
    "CROSS COMBINATION": "CROSS",
    "CROSS_COMBINATION": "CROSS",
    "PARENT COMBINATION": "CROSS",
    "PARENTAL COMBINATION": "CROSS",
    "HYBRID COMBINATION": "CROSS",
    "GENE SYMBOL": "GENE",
    "GENE_SYMBOL": "GENE",
    "GENE FAMILY NAME": "GENE",
    "GENE_FAMILY_NAME": "GENE",
    "QUANTITATIVE TRAIT LOCUS": "QTL",
    "QUANTITATIVE_TRAIT_LOCUS": "QTL",
    "QTL IDENTIFIER": "QTL",
    "QTL_IDENTIFIER": "QTL",
    "MOLECULAR MARKER": "MRK",
    "MOLECULAR_MARKER": "MRK",
    "GROWTH STAGE": "GST",
    "GROWTH_STAGE": "GST",
    "TRAIT": "TRT",
    "PHENOTYPE": "TRT",
    "QUALITY": "TRT",
    "CULTIVAR": "VAR",
    "VARIETY": "VAR",
}

RELATION_LABEL_ALIASES = {}


def _normalize_metric_label(label: str, aliases: Dict[str, str]) -> str:
    text = _normalize_text(label).upper()
    text = text.split("[", 1)[0].strip()
    text = re.split(r"\s{2,}", text, 1)[0].strip()
    return aliases.get(text, text)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


def _extract_field(block: str, tag: str) -> str:
    m = re.search(re.escape(f"[{tag}]") + r"\s*(.*?)(?=\n\[|$)", block, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _split_blocks(text: str, start_tag: str) -> List[str]:
    return [b.strip() for b in re.split(rf"(?={re.escape(start_tag)})", text) if b.strip()]


def _parse_typed_span(text: str) -> Tuple[str, str]:
    m = re.match(r"(.*?)\s*\(\[TYPE\]\s*(.*?)\)", text.strip(), flags=re.IGNORECASE)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return text.strip(), ""


def _dedupe_entities(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    result = []
    for e in items:
        label = _normalize_metric_label(e.get("label", ""), ENTITY_LABEL_ALIASES)
        key = (_normalize_text(e.get("text", "")).lower(), label)
        if not key[0] or not label or key in seen:
            continue
        seen.add(key)
        result.append({"text": e.get("text", ""), "label": label})
    return result


def _dedupe_relations(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    result = []
    for r in items:
        head_type = _normalize_metric_label(r.get("head_type", ""), ENTITY_LABEL_ALIASES)
        rel_label = _normalize_metric_label(r.get("label", ""), RELATION_LABEL_ALIASES)
        tail_type = _normalize_metric_label(r.get("tail_type", ""), ENTITY_LABEL_ALIASES)
        key = (
            _normalize_text(r.get("head", "")).lower(),
            head_type,
            rel_label,
            _normalize_text(r.get("tail", "")).lower(),
            tail_type,
        )
        if not key[0] or not rel_label or not key[3] or key in seen:
            continue
        seen.add(key)
        result.append({
            "head": r.get("head", ""),
            "head_type": head_type,
            "label": rel_label,
            "tail": r.get("tail", ""),
            "tail_type": tail_type,
        })
    return result


def _parse_schema_evidence_entities(text: str) -> List[Dict[str, str]]:
    entities = []
    for block in _split_blocks(text, "[ENTITY]"):
        ent_text = _extract_field(block, "ENTITY")
        ent_type = _extract_field(block, "TYPE")
        if ent_text and ent_type:
            entities.append({"text": ent_text, "label": ent_type})
    return _dedupe_entities(entities)


def _parse_schema_evidence_relations(text: str) -> List[Dict[str, str]]:
    relations = []
    for block in _split_blocks(text, "[HEAD]"):
        head_line = _extract_field(block, "HEAD")
        rel = _extract_field(block, "RELATION")
        tail_line = _extract_field(block, "TAIL")
        if not head_line or not rel or not tail_line:
            continue
        head, head_type = _parse_typed_span(head_line)
        tail, tail_type = _parse_typed_span(tail_line)
        relations.append({
            "head": head,
            "head_type": head_type,
            "label": rel,
            "tail": tail,
            "tail_type": tail_type,
        })
    return _dedupe_relations(relations)


def _strip_to_first_relevant_tag(text: str, task_type: str) -> str:
    """Remove chatty prefixes before the first extraction tag."""
    tags = ["[E]", "[ENTITY]"] if task_type == "ner" else ["[H]", "[HEAD]", "[TR]"]
    positions = [text.find(tag) for tag in tags if text.find(tag) >= 0]
    if positions:
        return text[min(positions):]
    return text


def parse_model_output(text: str, task_type: str):
    """Parse model-generated linearized output back to structured format.

    Supports both normal prediction format:
      NER: [E] span [T] type
      RE:  [H] head [T] head_type [R] rel [O] tail [T] tail_type

    and accidental evidence format:
      NER: [ENTITY]/[TYPE]/...
      RE:  [HEAD]/[RELATION]/[TAIL]/...
    """
    text = (text or "").strip()
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    text = _strip_to_first_relevant_tag(text, task_type)

    if task_type == "ner":
        if "[ENTITY]" in text and "[TYPE]" in text and "[E]" not in text:
            parsed = _parse_schema_evidence_entities(text)
        else:
            parsed = _dedupe_entities(parse_entities(text))
        return filter_entities_to_restricted_schema(parsed)

    if "[HEAD]" in text and "[RELATION]" in text and "[TAIL]" in text and "[H]" not in text:
        parsed = _parse_schema_evidence_relations(text)
    else:
        parsed = _dedupe_relations(parse_relations(text))
    return filter_relations_to_restricted_schema(parsed)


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

    type_metrics = compute_relation_type_f1(all_preds, all_golds, pred_sample_ids=pred_sids, gold_sample_ids=gold_sids)
    for rel_type, metrics in type_metrics.items():
        results[f"type_{rel_type}_f1"] = metrics["f1"]
        results[f"type_{rel_type}_precision"] = metrics["precision"]
        results[f"type_{rel_type}_recall"] = metrics["recall"]

    return results


def _canonical_task_type(task_type: str) -> str:
    t = str(task_type or "").lower()
    if t.endswith("_ner") or t == "ner" or t == "predict_ner":
        return "ner"
    if t.endswith("_re") or t == "re" or t == "predict_re":
        return "re"
    return "re" if "re" in t else "ner"


def compute_metrics_mixed(preds: List[str], labels: List[str], task_types: List[str]) -> Dict[str, float]:
    ner_preds, ner_labels = [], []
    re_preds, re_labels = [], []

    for p, g, t in zip(preds, labels, task_types):
        ct = _canonical_task_type(t)
        if ct == "ner":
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

    # Task-level F1 only, not per-type F1.
    task_f1s = []
    if "ner_f1" in results:
        task_f1s.append(results["ner_f1"])
    if "re_f1" in results:
        task_f1s.append(results["re_f1"])
    results["avg_f1"] = sum(task_f1s) / len(task_f1s) if task_f1s else 0.0

    return results


def build_compute_metrics(tokenizer, task_type: str, task_types: List[str] = None):
    """Build a HuggingFace Trainer-compatible compute_metrics function."""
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
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        preds = preds.astype(np.int64)
        labels = np.where(labels != -100, labels, pad_id).astype(np.int64)

        preds = np.where((preds < 0) | (preds >= vocab_size), pad_id, preds)
        labels = np.where((labels < 0) | (labels >= vocab_size), pad_id, labels)

        decoded_preds = tokenizer.batch_decode(preds.tolist(), skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels.tolist(), skip_special_tokens=True)

        if task_type == "ner":
            return compute_metrics_ner(decoded_preds, decoded_labels)
        if task_type == "re":
            return compute_metrics_re(decoded_preds, decoded_labels)

        if task_type == "mixed" and task_types is not None and len(task_types) == len(decoded_preds):
            return compute_metrics_mixed(decoded_preds, decoded_labels, task_types)

        # Fallback: infer from decoded labels first, because predictions can be empty.
        inferred_types = []
        for gold, pred in zip(decoded_labels, decoded_preds):
            probe = gold if gold.strip() else pred
            if "[H]" in probe or "[HEAD]" in probe or "[R]" in probe:
                inferred_types.append("re")
            else:
                inferred_types.append("ner")
        return compute_metrics_mixed(decoded_preds, decoded_labels, inferred_types)

    return compute_metrics
