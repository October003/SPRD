#!/usr/bin/env python3
"""Concurrent generation and strict-ish audit for EDKG-style auxiliary supervision V3."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


TAG_RE = re.compile(r"^\[([^\]]+)\]\s*(.*)$", re.MULTILINE)
WEAK_TRIGGERS = {"in", "of", "from", "by", "to", "for", "during", "with", "under", "and", "at", "on", "via"}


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
    rows: List[Dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: Sequence[Dict[str, Any]], path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(target)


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


def parse_tags(text: str) -> Dict[str, str]:
    tags: Dict[str, str] = {}
    matches = list(TAG_RE.finditer(text or ""))
    for index, match in enumerate(matches):
        key = match.group(1).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        value = (match.group(2) + text[start:end]).strip()
        value = re.sub(rf"^\s*{re.escape(match.group(2))}", match.group(2), value, count=1).strip()
        tags[key] = value
    return tags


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


def source_contains(text: str, value: str) -> bool:
    value = str(value or "").strip()
    return bool(value) and value in text


def normalize_trigger(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower().strip(".,;:"))


def audit_output(row: Dict[str, Any], output: str) -> Dict[str, Any]:
    task_type = str(row.get("task_type") or "")
    text = str(row.get("source_text") or "")
    tags = parse_tags(output)
    missing = [tag for tag in required_tags(task_type) if tag not in tags or not str(tags[tag]).strip()]
    diagnostics: List[str] = []
    if missing:
        diagnostics.append("missing_required_tags")
    if "```" in output:
        diagnostics.append("contains_markdown_fence")
    if task_type == "entity_evidence_v2":
        span = tags.get("EVIDENCE_SPAN", "")
        trigger = tags.get("CONTEXT_TRIGGER", "")
        if span and not source_contains(text, span):
            diagnostics.append("entity_evidence_span_not_in_text")
        if trigger and not source_contains(text, trigger):
            diagnostics.append("entity_context_trigger_not_in_text")
        if normalize_trigger(trigger) in WEAK_TRIGGERS:
            diagnostics.append("weak_entity_trigger")
    else:
        passage = tags.get("EVIDENCE_PASSAGE", "")
        trigger = tags.get("TRIGGER", "")
        if passage and not source_contains(text, passage):
            diagnostics.append("relation_evidence_passage_not_in_text")
        if trigger and passage and trigger not in passage:
            diagnostics.append("relation_trigger_not_in_passage")
        if trigger and normalize_trigger(trigger) in WEAK_TRIGGERS:
            diagnostics.append("weak_relation_trigger")
        relation = (row.get("gold_relations") or [{}])[0]
        if tags.get("HEAD") and tags.get("HEAD") != relation.get("head"):
            diagnostics.append("head_text_changed")
        if tags.get("TAIL") and tags.get("TAIL") != relation.get("tail"):
            diagnostics.append("tail_text_changed")
        if tags.get("RELATION") and tags.get("RELATION") != relation.get("label"):
            diagnostics.append("relation_label_changed")
    accepted = not missing and not diagnostics
    return {
        "accepted": accepted,
        "missing_tags": missing,
        "diagnostics": diagnostics,
        "parsed_tags": tags,
    }


class TeacherClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: int):
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(self, prompt: str, temperature: float, top_p: float, max_tokens: int) -> Tuple[str, Dict[str, Any]]:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only bracket-tag structured blocks exactly matching the requested format. No markdown.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        req = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            obj = json.loads(response.read().decode("utf-8"))
        message = obj["choices"][0].get("message") or {}
        return str(message.get("content") or "").strip(), {
            "finish_reason": obj["choices"][0].get("finish_reason"),
            "usage": obj.get("usage", {}),
            "reasoning_chars": len(str(message.get("reasoning_content") or "")),
        }


def generate_one(
    row: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    client = TeacherClient(cfg["base_url"], cfg["api_key"], cfg["model"], cfg["timeout"])
    attempts: List[Dict[str, Any]] = []
    started = time.time()
    for attempt in range(int(cfg["max_retries"])):
        try:
            output, meta = client.generate(
                str(row["prompt"]),
                float(cfg["temperature"]),
                float(cfg["top_p"]),
                int(cfg["max_tokens"]),
            )
            audit = audit_output(row, output)
            attempts.append({
                "attempt": attempt,
                "status": "generated",
                "output_text": output,
                "audit": audit,
                "response_meta": meta,
            })
            if audit["accepted"]:
                break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, RuntimeError) as exc:
            attempts.append({
                "attempt": attempt,
                "status": "failed",
                "error": str(exc),
                "audit": {"accepted": False, "missing_tags": required_tags(str(row.get("task_type"))), "diagnostics": ["request_failed"]},
            })
            time.sleep(1.5 * (attempt + 1))
    best = next((item for item in attempts if item.get("audit", {}).get("accepted")), attempts[-1])
    return {
        "id": row["id"],
        "source_id": row.get("source_id"),
        "raw_index": row.get("raw_index"),
        "relation_index": row.get("relation_index"),
        "task_type": row.get("task_type"),
        "relation_label": row.get("relation_label"),
        "source_text": row.get("source_text"),
        "gold_entities": row.get("gold_entities", []),
        "gold_relations": row.get("gold_relations", []),
        "teacher_model": cfg["model"],
        "evidence_status": "accepted" if best.get("audit", {}).get("accepted") else "rejected",
        "output_text": best.get("output_text", ""),
        "audit": best.get("audit", {}),
        "attempts": attempts if cfg["save_attempts"] else [],
        "latency_sec": round(time.time() - started, 3),
        "format_version": "aux_supervision_v3_teacher_output",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_path", default=".env.teacher.local")
    parser.add_argument("--prompt_path", default="artifacts/processed_data/evidence_v2/train_aux_supervision_v3_review_edkg_prompts.jsonl")
    parser.add_argument("--output_path", default="artifacts/processed_data/evidence_v2/deepseek_v4_pro_aux_v3_quality100.jsonl")
    parser.add_argument("--entity_limit", type=int, default=40)
    parser.add_argument("--relation_per_label", type=int, default=10)
    parser.add_argument("--max_records", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=5000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max_retries", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_attempts", action="store_true")
    args = parser.parse_args()

    load_env(args.env_path)
    cfg = {
        "base_url": os.environ["TEACHER_BASE_URL"],
        "api_key": os.environ["TEACHER_API_KEY"],
        "model": os.environ.get("TEACHER_MODEL", "deepseek-v4-pro"),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "max_retries": args.max_retries,
        "save_attempts": args.save_attempts,
    }
    prompts = load_jsonl(args.prompt_path)
    selected = choose_records(prompts, args.entity_limit, args.relation_per_label, args.seed, args.max_records)
    by_id = {row["id"]: row for row in selected}
    done: Dict[str, Dict[str, Any]] = {}
    if args.resume and Path(args.output_path).exists():
        for row in load_jsonl(args.output_path):
            if row.get("id") in by_id:
                done[str(row["id"])] = row
    pending = [row for row in selected if row["id"] not in done]
    results: Dict[str, Dict[str, Any]] = dict(done)

    with futures.ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as executor:
        future_map = {executor.submit(generate_one, row, cfg): row["id"] for row in pending}
        for future in futures.as_completed(future_map):
            row_id = future_map[future]
            try:
                result = future.result()
            except Exception as exc:
                original = by_id[row_id]
                result = {
                    "id": row_id,
                    "source_id": original.get("source_id"),
                    "task_type": original.get("task_type"),
                    "relation_label": original.get("relation_label"),
                    "evidence_status": "failed",
                    "output_text": "",
                    "audit": {"accepted": False, "diagnostics": [str(exc)], "missing_tags": required_tags(str(original.get("task_type")))},
                    "format_version": "aux_supervision_v3_teacher_output",
                }
            results[row_id] = result
            ordered = [results[row["id"]] for row in selected if row["id"] in results]
            save_jsonl(ordered, args.output_path)
            print(json.dumps({
                "done": len(results),
                "total": len(selected),
                "id": row_id,
                "status": result.get("evidence_status"),
                "diag": result.get("audit", {}).get("diagnostics", [])[:3],
            }, ensure_ascii=False), flush=True)

    ordered = [results[row["id"]] for row in selected if row["id"] in results]
    status_counts = Counter(row.get("evidence_status") for row in ordered)
    task_counts = Counter(row.get("task_type") for row in ordered)
    relation_counts = Counter(row.get("relation_label") for row in ordered if row.get("relation_label"))
    diag_counts = Counter()
    for row in ordered:
        diag_counts.update(row.get("audit", {}).get("diagnostics", []))
    report = {
        "prompt_path": args.prompt_path,
        "output_path": args.output_path,
        "teacher_model": cfg["model"],
        "selected_records": len(selected),
        "written_records": len(ordered),
        "status_counts": dict(status_counts),
        "task_counts": dict(task_counts),
        "relation_counts": dict(relation_counts),
        "diagnostic_counts": dict(diag_counts.most_common()),
        "accepted_rate": round(status_counts.get("accepted", 0) / max(len(ordered), 1), 6),
    }
    Path(args.output_path + ".report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
