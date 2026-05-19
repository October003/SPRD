import json
import re
import os
from typing import List, Dict, Any, Optional
from datasets import Dataset, DatasetDict


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def linearize_entities(entities: List[Dict]) -> str:
    parts = []
    for e in entities:
        parts.append(f"[E] {e['text']} [T] {e['label']}")
    return " ".join(parts)


def linearize_relations(relations: List[Dict]) -> str:
    parts = []
    for r in relations:
        parts.append(f"[H] {r['head']} [T] {r['head_type']} [R] {r['label']} [O] {r['tail']} [T] {r['tail_type']}")
    return " ".join(parts)


def linearize_sample(sample: Dict, pipeline: bool = False) -> str:
    """Linearize sample for model output.

    Args:
        pipeline: If True, RE task only outputs relations (entities are in input).
    """
    task_type = "ner" if not sample.get("relations") else "re"

    if pipeline and task_type == "re":
        # Pipeline mode: RE only outputs relations
        return linearize_relations(sample.get("relations", []))
    else:
        # NER mode or end-to-end: output entities + relations
        parts = []
        if sample.get("entities"):
            parts.append(linearize_entities(sample["entities"]))
        if sample.get("relations"):
            parts.append(linearize_relations(sample["relations"]))
        return " ".join(parts)


def get_re_input_with_entities(text: str, entities: List[Dict]) -> str:
    """Build RE input with gold entities for pipeline mode."""
    entity_str = linearize_entities(entities)
    return f"{text} [SEP] {entity_str}"


def parse_entities(text: str) -> List[Dict]:
    entities = []
    pattern = r"\[E\]\s*(.*?)\s*\[T\]\s*(.*?)(?=\s*\[E\]|$)"
    for m in re.finditer(pattern, text):
        entities.append({"text": m.group(1).strip(), "label": m.group(2).strip()})
    return entities


def parse_relations(text: str) -> List[Dict]:
    relations = []
    pattern = r"\[H\]\s*(.*?)\s*\[T\]\s*(.*?)\s*\[R\]\s*(.*?)\s*\[O\]\s*(.*?)\s*\[T\]\s*(.*?)(?=\s*\[H\]|$)"
    for m in re.finditer(pattern, text):
        relations.append({
            "head": m.group(1).strip(),
            "head_type": m.group(2).strip(),
            "label": m.group(3).strip(),
            "tail": m.group(4).strip(),
            "tail_type": m.group(5).strip(),
        })
    return relations


def load_dataset(dataset_dir: str, pipeline_re: bool = False) -> DatasetDict:
    splits = {}
    for split in ["train", "val", "test"]:
        path = os.path.join(dataset_dir, f"{split}.json")
        if os.path.exists(path):
            raw = load_jsonl(path)
            for sample in raw:
                sample["linearized"] = linearize_sample(sample, pipeline=pipeline_re)
                sample["task_type"] = "ner" if not sample.get("relations") else "re"
            splits[split] = Dataset.from_list(raw)
    return DatasetDict(splits)


def load_augmented(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_augmented(data: List[Dict], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
