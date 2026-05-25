import json
import os
import re
from typing import List, Dict, Any, Optional, Iterable

from datasets import Dataset, DatasetDict
from schema import is_locatable


def _ensure_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return []


def _normalize_space(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def _clean_field(text: str) -> str:
    """Clean parsed tag values and remove likely trailing control fragments."""
    text = _normalize_space(text)
    # If a model accidentally continues with another tag inside a field, cut there.
    for tag in ["[E]", "[H]", "[R]", "[O]", "[ENTITY]", "[HEAD]", "[RELATION]", "[TAIL]", "[SUPPORTED]"]:
        idx = text.find(tag)
        if idx > 0:
            text = text[:idx].strip()
    return text.strip()


def _dedupe_entities(entities: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    seen = set()
    result = []
    for e in entities or []:
        text = _clean_field(e.get("text", ""))
        label = _clean_field(e.get("label", "")).upper()
        if not text or not label:
            continue
        key = (text.lower(), label)
        if key in seen:
            continue
        seen.add(key)
        result.append({"text": text, "label": label})
    return result


def _dedupe_relations(relations: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    seen = set()
    result = []
    for r in relations or []:
        item = {
            "head": _clean_field(r.get("head", "")),
            "head_type": _clean_field(r.get("head_type", "")).upper(),
            "label": _clean_field(r.get("label", "")).upper(),
            "tail": _clean_field(r.get("tail", "")),
            "tail_type": _clean_field(r.get("tail_type", "")).upper(),
        }
        if not item["head"] or not item["label"] or not item["tail"]:
            continue
        key = (
            item["head"].lower(), item["head_type"],
            item["label"], item["tail"].lower(), item["tail_type"],
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load .json array/object or .jsonl records.

    The historical name is load_jsonl, but project datasets are often .json arrays.
    This function supports both formats.
    """
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        return []

    # JSON array or object
    if content[0] in "[{":
        data = json.loads(content)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            # Common wrappers.
            for key in ("data", "samples", "records", "train"):
                if isinstance(data.get(key), list):
                    return data[key]
            return [data]
        raise ValueError(f"Unsupported JSON root type in {path}: {type(data)}")

    # JSONL
    rows = []
    for line_no, line in enumerate(content.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Each JSONL line must be an object; got {type(item)} at line {line_no}")
        rows.append(item)
    return rows


def save_json_or_jsonl(data: List[Dict[str, Any]], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if path.endswith(".jsonl"):
        with open(path, "w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


RESTRICTED_ENTITY_LABELS = {"BM", "CROP", "GENE", "TRT"}
RESTRICTED_RELATION_LABELS = {"AFF", "CON", "HAS", "USE", "OCI", "LOI"}


def filter_entities_to_restricted_schema(entities: List[Dict], text: Optional[str] = None) -> List[Dict[str, str]]:
    filtered = []
    seen = set()
    for e in entities or []:
        ent = {
            "text": _clean_field(e.get("text", "")),
            "label": _clean_field(e.get("label", "")).upper(),
        }
        if not ent["text"] or ent["label"] not in RESTRICTED_ENTITY_LABELS:
            continue
        if text is not None and not is_locatable(ent["text"], text):
            continue
        key = (ent["text"].lower(), ent["label"])
        if key in seen:
            continue
        seen.add(key)
        filtered.append(ent)
    return filtered


def filter_relations_to_restricted_schema(relations: List[Dict], entities: Optional[List[Dict]] = None) -> List[Dict[str, str]]:
    allowed_entities = None
    if entities is not None:
        allowed_entities = {
            (_clean_field(e.get("text", "")).lower(), _clean_field(e.get("label", "")).upper())
            for e in entities or []
            if _clean_field(e.get("text", "")) and _clean_field(e.get("label", ""))
        }

    filtered = []
    seen = set()
    for r in relations or []:
        item = {
            "head": _clean_field(r.get("head", "")),
            "head_type": _clean_field(r.get("head_type", "")).upper(),
            "label": _clean_field(r.get("label", "")).upper(),
            "tail": _clean_field(r.get("tail", "")),
            "tail_type": _clean_field(r.get("tail_type", "")).upper(),
        }
        if (
            not item["head"]
            or not item["tail"]
            or item["head_type"] not in RESTRICTED_ENTITY_LABELS
            or item["tail_type"] not in RESTRICTED_ENTITY_LABELS
            or item["label"] not in RESTRICTED_RELATION_LABELS
        ):
            continue
        if allowed_entities is not None:
            if (item["head"].lower(), item["head_type"]) not in allowed_entities:
                continue
            if (item["tail"].lower(), item["tail_type"]) not in allowed_entities:
                continue
        key = (
            item["head"].lower(), item["head_type"], item["label"], item["tail"].lower(), item["tail_type"]
        )
        if key in seen:
            continue
        seen.add(key)
        filtered.append(item)
    return filtered


def linearize_entities(entities: List[Dict]) -> str:
    parts = []
    for e in _dedupe_entities(entities):
        parts.append(f"[E] {e['text']} [T] {e['label']}")
    return " ".join(parts)


def linearize_relations(relations: List[Dict]) -> str:
    parts = []
    for r in _dedupe_relations(relations):
        parts.append(
            f"[H] {r['head']} [T] {r['head_type']} "
            f"[R] {r['label']} [O] {r['tail']} [T] {r['tail_type']}"
        )
    return " ".join(parts)


def infer_task_type(sample: Dict[str, Any]) -> str:
    """Infer only when task_type is absent. Existing task_type is authoritative."""
    task_type = sample.get("task_type")
    if task_type:
        task_type = str(task_type)
        if task_type.startswith("predict_"):
            return task_type.replace("predict_", "", 1)
        if task_type in {"ner", "re"}:
            return task_type
        if task_type.endswith("_ner"):
            return "ner"
        if task_type.endswith("_re"):
            return "re"

    return "re" if sample.get("relations") else "ner"


def linearize_sample(sample: Dict, pipeline: bool = False, task_type: Optional[str] = None) -> str:
    """Linearize sample for model output.

    Important: task_type is respected. A raw sample may contain both entities and
    relations, but after expand_ie_tasks() the NER instance must output entities
    only. This fixes accidental NER→RE target leakage.
    """
    task = task_type or infer_task_type(sample)

    if task == "ner":
        return linearize_entities(sample.get("entities", []))

    if task == "re":
        rel_text = linearize_relations(sample.get("relations", []))
        if pipeline:
            return rel_text

        ent_text = linearize_entities(sample.get("entities", []))
        return " ".join(x for x in [ent_text, rel_text] if x)

    # verify/candidate tasks should use explicit targets, not linearized gold.
    if str(task).startswith("verify_"):
        return sample.get("verify_target", "")

    return ""


def get_re_input_with_entities(text: str, entities: List[Dict]) -> str:
    """Build RE input with externally supplied entities."""
    entity_str = linearize_entities(entities)
    return f"{text} [SEP] {entity_str}".strip()


def parse_entities(text: str) -> List[Dict]:
    """Parse [E] span [T] type format robustly."""
    text = str(text or "")
    # Remove chatty prefix before first entity tag.
    idx = text.find("[E]")
    if idx > 0:
        text = text[idx:]

    entities = []
    pattern = r"\[E\]\s*(.*?)\s*\[T\]\s*(.*?)(?=\s*(?:\[E\]|\[H\]|\[ENTITY\]|\[HEAD\]|$))"
    for m in re.finditer(pattern, text, flags=re.DOTALL):
        entities.append({"text": m.group(1), "label": m.group(2)})
    return _dedupe_entities(entities)


def parse_relations(text: str) -> List[Dict]:
    """Parse [H] head [T] htype [R] rel [O] tail [T] ttype format robustly."""
    text = str(text or "")
    idx = text.find("[H]")
    if idx > 0:
        text = text[idx:]

    relations = []
    pattern = (
        r"\[H\]\s*(.*?)\s*\[T\]\s*(.*?)\s*"
        r"\[R\]\s*(.*?)\s*\[O\]\s*(.*?)\s*\[T\]\s*"
        r"(.*?)(?=\s*(?:\[H\]|\[E\]|\[HEAD\]|\[ENTITY\]|$))"
    )
    for m in re.finditer(pattern, text, flags=re.DOTALL):
        relations.append({
            "head": m.group(1),
            "head_type": m.group(2),
            "label": m.group(3),
            "tail": m.group(4),
            "tail_type": m.group(5),
        })
    return _dedupe_relations(relations)


def expand_ie_tasks(raw_samples: List[Dict], pipeline_re: bool = False) -> List[Dict]:
    """Expand raw samples into NER and RE task examples.

    - Samples with entities produce a NER instance.
    - Samples with relations produce a RE instance.
    - Empty samples still produce an empty NER instance for robustness.
    """
    examples = []

    for idx, s in enumerate(raw_samples):
        base = dict(s)
        base.setdefault("sample_id", s.get("sample_id", s.get("id", idx)))
        base["entities"] = _ensure_list(base.get("entities"))
        base["relations"] = _ensure_list(base.get("relations"))

        if base.get("entities"):
            ner_s = dict(base)
            ner_s["task_type"] = "ner"
            ner_s["linearized"] = linearize_entities(base["entities"])
            examples.append(ner_s)

        if base.get("relations"):
            re_s = dict(base)
            re_s["task_type"] = "re"
            re_s["linearized"] = linearize_sample(re_s, pipeline=pipeline_re, task_type="re")
            examples.append(re_s)

        if not base.get("entities") and not base.get("relations"):
            empty_s = dict(base)
            empty_s["task_type"] = "ner"
            empty_s["linearized"] = ""
            examples.append(empty_s)

    return examples


def load_dataset(dataset_dir: str, pipeline_re: bool = False) -> DatasetDict:
    splits = {}
    for split in ["train", "val", "test"]:
        candidates = [
            os.path.join(dataset_dir, f"{split}.json"),
            os.path.join(dataset_dir, f"{split}.jsonl"),
        ]
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path:
            raw = load_jsonl(path)
            expanded = expand_ie_tasks(raw, pipeline_re=pipeline_re)
            splits[split] = Dataset.from_list(expanded)
    if not splits:
        raise FileNotFoundError(f"No train/val/test json/jsonl files found under {dataset_dir}")
    return DatasetDict(splits)


def load_augmented(path: str) -> List[Dict]:
    """Load SPRD augmented samples without flattening nested fields."""
    return load_jsonl(path)


def save_augmented(data: List[Dict], path: str):
    save_json_or_jsonl(data, path)
