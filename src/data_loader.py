import json
import os
import re
from typing import List, Dict, Any, Optional, Iterable, Tuple, Set

try:
    from datasets import Dataset, DatasetDict
except ImportError:  # Allows parser/IO utilities to be imported without datasets installed.
    Dataset = None
    DatasetDict = None

from schema import is_locatable, load_schema, DEFAULT_ENTITY_TYPES, DEFAULT_RELATION_TYPES


# -----------------------------------------------------------------------------
# Basic normalization helpers
# -----------------------------------------------------------------------------

def _ensure_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return []


def _normalize_space(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def _clean_field(text: Any) -> str:
    """Clean parsed tag values and remove likely trailing control fragments."""
    text = _normalize_space(text)
    # If a model accidentally continues with another tag inside a field, cut there.
    for tag in ["[E]", "[H]", "[R]", "[O]", "[ENTITY]", "[HEAD]", "[RELATION]", "[TAIL]", "[SUPPORTED]"]:
        idx = text.find(tag)
        if idx > 0:
            text = text[:idx].strip()
    return text.strip()


def _normalize_label(value: Any) -> str:
    return _clean_field(value).upper()


# -----------------------------------------------------------------------------
# Dataset I/O
# -----------------------------------------------------------------------------

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load .json array/object or .jsonl records.

    The historical name is ``load_jsonl``, but project datasets are often .json
    arrays. This loader supports all of the following:

    1. a JSON list: [{...}, {...}]
    2. a JSON object wrapper: {"data": [...]}, {"samples": [...]}, etc.
    3. standard JSONL: one JSON object per line

    Important fix: standard JSONL files start with ``{`` on the first line, so
    we must not assume that any file starting with ``{`` is a single JSON object.
    We first try whole-file JSON, then fall back to line-by-line JSONL parsing.
    """
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        return []

    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            # Common wrappers.
            for key in ("data", "samples", "records", "train", "val", "test"):
                if isinstance(data.get(key), list):
                    return data[key]
            return [data]
        raise ValueError(f"Unsupported JSON root type in {path}: {type(data)}")
    except json.JSONDecodeError:
        # Not a valid whole-file JSON document; parse as JSONL below.
        pass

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
            raise ValueError(
                f"Each JSONL line must be an object; got {type(item)} at {path}:{line_no}"
            )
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


# -----------------------------------------------------------------------------
# Label schema
# -----------------------------------------------------------------------------
# Keep the original project schema-loading behavior:
#   1. Prefer configs/schema.yaml if present.
#   2. Otherwise use load_schema() defaults from schema.py.
# Do NOT replace this with a hard-coded four-label schema.

def _labels_from_schema(schema: Optional[Dict[str, Any]], key: str, fallback: Iterable[str]) -> Set[str]:
    if not schema:
        return {_normalize_label(v) for v in fallback if _normalize_label(v)}
    values = schema.get(key)
    if not values:
        return {_normalize_label(v) for v in fallback if _normalize_label(v)}
    if isinstance(values, dict):
        return {_normalize_label(k) for k in values.keys() if _normalize_label(k)}
    if isinstance(values, (list, tuple, set)):
        return {_normalize_label(v) for v in values if _normalize_label(v)}
    return {_normalize_label(v) for v in fallback if _normalize_label(v)}


def _load_active_schema() -> Dict[str, Any]:
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    config_path = os.path.join(root, "configs", "schema.yaml")
    if os.path.exists(config_path):
        return load_schema(config_path=config_path)
    return load_schema()


ACTIVE_SCHEMA = _load_active_schema()
ACTIVE_ENTITY_LABELS: Set[str] = _labels_from_schema(ACTIVE_SCHEMA, "entity_types", DEFAULT_ENTITY_TYPES)
ACTIVE_RELATION_LABELS: Set[str] = _labels_from_schema(ACTIVE_SCHEMA, "relation_types", DEFAULT_RELATION_TYPES)

# Backward-compatible names used by existing train/evaluate code.
RESTRICTED_ENTITY_LABELS: Set[str] = set(ACTIVE_ENTITY_LABELS)
RESTRICTED_RELATION_LABELS: Set[str] = set(ACTIVE_RELATION_LABELS)


def get_entity_labels(schema: Optional[Dict[str, Any]] = None) -> Set[str]:
    """Return active entity labels from an explicit schema or the process schema."""
    if schema is not None:
        return _labels_from_schema(schema, "entity_types", DEFAULT_ENTITY_TYPES)
    return set(RESTRICTED_ENTITY_LABELS)


def get_relation_labels(schema: Optional[Dict[str, Any]] = None) -> Set[str]:
    """Return active relation labels from an explicit schema or the process schema."""
    if schema is not None:
        return _labels_from_schema(schema, "relation_types", DEFAULT_RELATION_TYPES)
    return set(RESTRICTED_RELATION_LABELS)


def set_restricted_schema(
    entity_labels: Optional[Iterable[str]] = None,
    relation_labels: Optional[Iterable[str]] = None,
    schema: Optional[Dict[str, Any]] = None,
) -> None:
    """Set the process-wide restricted labels used by legacy callers.

    Prefer passing ``schema=load_schema(...)`` or directly passing labels. This
    keeps older functions working while avoiding scattered hard-coded label sets.
    """
    global RESTRICTED_ENTITY_LABELS, RESTRICTED_RELATION_LABELS

    if schema is not None:
        RESTRICTED_ENTITY_LABELS = _labels_from_schema(schema, "entity_types", DEFAULT_ENTITY_TYPES)
        RESTRICTED_RELATION_LABELS = _labels_from_schema(schema, "relation_types", DEFAULT_RELATION_TYPES)
        return

    if entity_labels is not None:
        RESTRICTED_ENTITY_LABELS = {_normalize_label(x) for x in entity_labels if _normalize_label(x)}
    if relation_labels is not None:
        RESTRICTED_RELATION_LABELS = {_normalize_label(x) for x in relation_labels if _normalize_label(x)}


def is_supported_entity_label(label: Any, schema: Optional[Dict[str, Any]] = None) -> bool:
    return _normalize_label(label) in get_entity_labels(schema)


def is_supported_relation_label(label: Any, schema: Optional[Dict[str, Any]] = None) -> bool:
    return _normalize_label(label) in get_relation_labels(schema)


def make_task_key(sample: Dict[str, Any], task_type: Optional[str] = None) -> Tuple[str, str]:
    """Stable key for augmented/train/eval task matching.

    Use sample_id/id when available. Falling back to text preserves compatibility
    for old datasets, but prevents duplicate text from colliding when ids exist.
    """
    task = str(task_type or sample.get("task_type") or infer_task_type(sample))
    sid = sample.get("sample_id", sample.get("id"))
    if sid is not None:
        return str(sid), task
    return str(sample.get("text", "")), task


# -----------------------------------------------------------------------------
# Deduplication and schema filtering
# -----------------------------------------------------------------------------

def _dedupe_entities(entities: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    seen = set()
    result = []
    for e in entities or []:
        text = _clean_field(e.get("text", ""))
        label = _normalize_label(e.get("label", ""))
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
            "head_type": _normalize_label(r.get("head_type", "")),
            "label": _normalize_label(r.get("label", "")),
            "tail": _clean_field(r.get("tail", "")),
            "tail_type": _normalize_label(r.get("tail_type", "")),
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


def filter_entities_to_restricted_schema(
    entities: List[Dict],
    text: Optional[str] = None,
    schema: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    allowed_labels = get_entity_labels(schema)
    filtered = []
    seen = set()
    for e in entities or []:
        ent = {
            "text": _clean_field(e.get("text", "")),
            "label": _normalize_label(e.get("label", "")),
        }
        if not ent["text"] or ent["label"] not in allowed_labels:
            continue
        if text is not None and not is_locatable(ent["text"], text):
            continue
        key = (ent["text"].lower(), ent["label"])
        if key in seen:
            continue
        seen.add(key)
        filtered.append(ent)
    return filtered


def filter_relations_to_restricted_schema(
    relations: List[Dict],
    entities: Optional[List[Dict]] = None,
    schema: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    allowed_entity_labels = get_entity_labels(schema)
    allowed_relation_labels = get_relation_labels(schema)

    allowed_entities = None
    if entities is not None:
        allowed_entities = {
            (_clean_field(e.get("text", "")).lower(), _normalize_label(e.get("label", "")))
            for e in entities or []
            if _clean_field(e.get("text", "")) and _normalize_label(e.get("label", ""))
        }

    filtered = []
    seen = set()
    for r in relations or []:
        item = {
            "head": _clean_field(r.get("head", "")),
            "head_type": _normalize_label(r.get("head_type", "")),
            "label": _normalize_label(r.get("label", "")),
            "tail": _clean_field(r.get("tail", "")),
            "tail_type": _normalize_label(r.get("tail_type", "")),
        }
        if (
            not item["head"]
            or not item["tail"]
            or item["head_type"] not in allowed_entity_labels
            or item["tail_type"] not in allowed_entity_labels
            or item["label"] not in allowed_relation_labels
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


# -----------------------------------------------------------------------------
# Linearization
# -----------------------------------------------------------------------------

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

    ``task_type`` is respected. A raw sample may contain both entities and
    relations, but after ``expand_ie_tasks()`` the NER instance must output only
    entities and the RE instance must output only relations.

    ``pipeline`` is kept for API compatibility. It no longer changes the RE
    target because entities should belong in the RE input, not the RE output.
    """
    task = task_type or infer_task_type(sample)

    if task == "ner":
        return linearize_entities(sample.get("entities", []))

    if task == "re":
        return linearize_relations(sample.get("relations", []))

    # verify/candidate tasks should use explicit targets, not linearized gold.
    if str(task).startswith("verify_"):
        return sample.get("verify_target", "")

    return ""


def get_re_input_with_entities(text: str, entities: List[Dict]) -> str:
    """Build RE input with externally supplied entities."""
    entity_str = linearize_entities(entities)
    return f"{text} [SEP] {entity_str}".strip()


# -----------------------------------------------------------------------------
# Parsers
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# Task expansion and dataset loading
# -----------------------------------------------------------------------------

def expand_ie_tasks(raw_samples: List[Dict], pipeline_re: bool = False) -> List[Dict]:
    """Expand raw samples into NER and RE task examples.

    - Samples with entities produce a NER instance.
    - Samples with relations produce a RE instance.
    - Empty samples still produce an empty NER instance for robustness.

    Each expanded task keeps a stable ``sample_id`` and ``raw_index`` so that
    downstream augmentation/evaluation can avoid matching by text alone.
    """
    examples = []

    for idx, s in enumerate(raw_samples):
        base = dict(s)
        base.setdefault("sample_id", s.get("sample_id", s.get("id", idx)))
        base.setdefault("raw_index", idx)
        base["entities"] = _ensure_list(base.get("entities"))
        base["relations"] = _ensure_list(base.get("relations"))

        if base.get("entities"):
            ner_s = dict(base)
            ner_s["task_type"] = "ner"
            ner_s["task_key"] = "::".join(make_task_key(ner_s, "ner"))
            ner_s["linearized"] = linearize_entities(base["entities"])
            examples.append(ner_s)

        if base.get("relations"):
            re_s = dict(base)
            re_s["task_type"] = "re"
            re_s["task_key"] = "::".join(make_task_key(re_s, "re"))
            re_s["linearized"] = linearize_sample(re_s, pipeline=pipeline_re, task_type="re")
            examples.append(re_s)

        if not base.get("entities") and not base.get("relations"):
            empty_s = dict(base)
            empty_s["task_type"] = "ner"
            empty_s["task_key"] = "::".join(make_task_key(empty_s, "ner"))
            empty_s["linearized"] = ""
            examples.append(empty_s)

    return examples


def load_dataset(dataset_dir: str, pipeline_re: bool = False) -> DatasetDict:
    if Dataset is None or DatasetDict is None:
        raise ImportError("The datasets package is required for load_dataset(). Install it with: pip install datasets")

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
