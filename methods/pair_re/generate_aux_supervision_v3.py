#!/usr/bin/env python3
"""Generate a small EDKG-style auxiliary supervision batch with an OpenAI-compatible teacher."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def load_env(path: str) -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: Sequence[Dict[str, Any]], path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def choose_records(
    rows: Sequence[Dict[str, Any]],
    entity_limit: int,
    relation_per_label: int,
    seed: int,
    max_records: Optional[int],
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    entity_rows = [row for row in rows if row.get("task_type") == "entity_evidence_v2"]
    relation_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("task_type") == "relation_evidence_v2":
            relation_groups[str(row.get("relation_label") or "UNKNOWN")].append(row)

    rng.shuffle(entity_rows)
    selected = entity_rows[: max(0, entity_limit)]
    for label in sorted(relation_groups):
        bucket = relation_groups[label]
        rng.shuffle(bucket)
        selected.extend(bucket[: max(0, relation_per_label)])
    if max_records is not None:
        selected = selected[:max_records]
    return selected


class TeacherClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: int, max_retries: int):
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(self, prompt: str, temperature: float, top_p: float, max_tokens: int) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Output only the requested structured auxiliary supervision blocks. Do not add markdown.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_error: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            request = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    obj = json.loads(response.read().decode("utf-8"))
                return str(obj["choices"][0]["message"]["content"]).strip()
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"teacher request failed: {last_error}")


def required_tags(task_type: str) -> List[str]:
    if task_type == "entity_evidence_v2":
        return [
            "ENTITY", "TYPE", "START", "END", "ENTITY_KNOWLEDGE",
            "EVIDENCE_SPAN", "CONTEXT_TRIGGER", "BOUNDARY_REASON", "STRUCTURED_TEMPLATE",
        ]
    return [
        "HEAD", "HEAD_TYPE", "HEAD_START", "HEAD_END", "RELATION", "TAIL",
        "TAIL_TYPE", "TAIL_START", "TAIL_END", "EDKG_RULE", "EVIDENCE_PASSAGE",
        "TRIGGER", "ARGUMENT_LINK", "RELATION_REASON", "POSITIVE_PATTERN",
        "STRUCTURED_TEMPLATE", "CONFUSION_CHECK",
    ]


def basic_check(output: str, task_type: str) -> Dict[str, Any]:
    missing = [tag for tag in required_tags(task_type) if f"[{tag}]" not in output]
    return {
        "has_all_required_tags": not missing,
        "missing_tags": missing,
        "contains_markdown_fence": "```" in output,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_path", default=".env.teacher.local")
    parser.add_argument("--prompt_path", default="artifacts/processed_data/evidence_v2/train_aux_supervision_v3_review_edkg_prompts.jsonl")
    parser.add_argument("--output_path", default="artifacts/processed_data/evidence_v2/deepseek_v4_pro_aux_v3_sample.jsonl")
    parser.add_argument("--entity_limit", type=int, default=10)
    parser.add_argument("--relation_per_label", type=int, default=5)
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=1200)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    load_env(args.env_path)
    base_url = os.environ.get("TEACHER_BASE_URL")
    api_key = os.environ.get("TEACHER_API_KEY")
    model = os.environ.get("TEACHER_MODEL", "deepseek-v4-pro")
    if not base_url or not api_key:
        raise ValueError("TEACHER_BASE_URL and TEACHER_API_KEY are required")

    rows = load_jsonl(args.prompt_path)
    selected = choose_records(rows, args.entity_limit, args.relation_per_label, args.seed, args.max_records)
    done: Dict[str, Dict[str, Any]] = {}
    if args.resume and Path(args.output_path).exists():
        for row in load_jsonl(args.output_path):
            done[str(row.get("id"))] = row

    client = TeacherClient(base_url, api_key, model, args.timeout, args.max_retries)
    outputs: List[Dict[str, Any]] = [done[row["id"]] for row in selected if row["id"] in done]
    stats: Counter[str] = Counter()
    stats.update(row.get("task_type", "unknown") for row in outputs)

    for index, row in enumerate(selected, 1):
        if row["id"] in done:
            continue
        started = time.time()
        try:
            text = client.generate(row["prompt"], args.temperature, args.top_p, args.max_tokens)
            check = basic_check(text, str(row.get("task_type")))
            status = "generated"
            error = ""
        except Exception as exc:
            text = ""
            check = {"has_all_required_tags": False, "missing_tags": required_tags(str(row.get("task_type")))}
            status = "failed"
            error = str(exc)
        out = {
            "id": row["id"],
            "source_id": row.get("source_id"),
            "raw_index": row.get("raw_index"),
            "relation_index": row.get("relation_index"),
            "task_type": row.get("task_type"),
            "relation_label": row.get("relation_label"),
            "source_text": row.get("source_text"),
            "gold_entities": row.get("gold_entities", []),
            "gold_relations": row.get("gold_relations", []),
            "teacher_model": model,
            "status": status,
            "error": error,
            "latency_sec": round(time.time() - started, 3),
            "output_text": text,
            "basic_check": check,
            "format_version": "aux_supervision_v3_teacher_output",
        }
        outputs.append(out)
        save_jsonl(outputs, args.output_path)
        stats[str(row.get("task_type"))] += 1
        print(json.dumps({
            "progress": f"{index}/{len(selected)}",
            "id": row["id"],
            "status": status,
            "has_all_required_tags": check.get("has_all_required_tags"),
        }, ensure_ascii=False), flush=True)

    report = {
        "prompt_path": args.prompt_path,
        "output_path": args.output_path,
        "teacher_model": model,
        "selected_records": len(selected),
        "written_records": len(outputs),
        "task_counts": dict(stats),
        "basic_pass": sum(1 for row in outputs if row.get("basic_check", {}).get("has_all_required_tags")),
        "failed": sum(1 for row in outputs if row.get("status") == "failed"),
    }
    Path(args.output_path + ".report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
