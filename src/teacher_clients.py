"""Minimal OpenAI-compatible teacher client for SPRD.

适用场景：
- 一个 OpenAI-compatible 中转站 base_url
- 一个 api_key
- 只需要在 YAML 里切换 model 名称 / temperature

augment_sprd.py 需要：
- load_teacher_pool(config_path, mode) -> List[TeacherClient]
- teacher.generate(prompt) -> str
- teacher.get_stats() -> dict
- teacher.cfg.name / teacher.cfg.model
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import yaml
from openai import OpenAI, APIError, RateLimitError, APITimeoutError

logger = logging.getLogger(__name__)


@dataclass
class TeacherConfig:
    name: str
    model: str
    api_key: str
    base_url: str
    temperature: float = 0.3
    max_tokens: int = 4096
    timeout: float = 120.0
    max_retries: int = 5
    enabled: bool = True
    system_prompt: str = (
        "You are an expert information extraction annotator in the agricultural and biological domain. "
        "Follow the requested schema and output format exactly. Do not add markdown fences or extra explanations."
    )


class TeacherClient:
    """Single OpenAI-compatible client."""

    def __init__(self, cfg: TeacherConfig):
        if not cfg.api_key:
            raise ValueError(f"Missing api_key for teacher {cfg.name}")
        if not cfg.base_url:
            raise ValueError(f"Missing base_url for teacher {cfg.name}")

        self.cfg = cfg
        self.client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url, timeout=cfg.timeout)
        self.total_tokens = 0
        self.total_calls = 0
        self.total_failures = 0

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        max_retries: Optional[int] = None,
    ) -> str:
        if not prompt or not str(prompt).strip():
            return ""

        temp = self.cfg.temperature if temperature is None else temperature
        tokens = self.cfg.max_tokens if max_tokens is None else max_tokens
        retries = self.cfg.max_retries if max_retries is None else max_retries
        sys_prompt = self.cfg.system_prompt if system_prompt is None else system_prompt

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ]

        last_error = None
        for attempt in range(retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,
                    temperature=temp,
                    max_tokens=tokens,
                )
                text = (resp.choices[0].message.content or "").strip()
                if getattr(resp, "usage", None):
                    self.total_tokens += getattr(resp.usage, "total_tokens", 0) or 0
                self.total_calls += 1
                return text

            except RateLimitError as exc:
                last_error = exc
                wait = min(120, (2 ** attempt) * 5) + random.uniform(0, 1.5)
                logger.warning("[%s] rate limited, sleep %.1fs", self.cfg.name, wait)
                time.sleep(wait)

            except APITimeoutError as exc:
                last_error = exc
                wait = min(60, (2 ** attempt) * 3) + random.uniform(0, 1.0)
                logger.warning("[%s] timeout, sleep %.1fs", self.cfg.name, wait)
                time.sleep(wait)

            except APIError as exc:
                last_error = exc
                wait = min(60, (2 ** attempt) * 2) + random.uniform(0, 1.0)
                logger.warning("[%s] API error: %s, sleep %.1fs", self.cfg.name, exc, wait)
                if attempt == retries - 1:
                    break
                time.sleep(wait)

            except Exception as exc:
                last_error = exc
                wait = min(60, (2 ** attempt) * 2) + random.uniform(0, 1.0)
                logger.warning("[%s] unexpected error: %s, sleep %.1fs", self.cfg.name, exc, wait)
                if attempt == retries - 1:
                    break
                time.sleep(wait)

        self.total_failures += 1
        raise RuntimeError(f"[{self.cfg.name}] generation failed after {retries} retries: {last_error}") from last_error

    def get_stats(self) -> dict:
        return {
            "name": self.cfg.name,
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "base_url": self.cfg.base_url,
            "total_tokens": self.total_tokens,
            "total_calls": self.total_calls,
            "total_failures": self.total_failures,
        }


def _merge_global(item: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    merged = {
        "api_key": cfg.get("api_key", ""),
        "base_url": cfg.get("base_url", ""),
        "max_tokens": cfg.get("max_tokens", 4096),
        "timeout": cfg.get("timeout", 120.0),
        "max_retries": cfg.get("max_retries", 5),
        "system_prompt": cfg.get(
            "system_prompt",
            "You are an expert information extraction annotator in the agricultural and biological domain. "
            "Follow the requested schema and output format exactly. Do not add markdown fences or extra explanations.",
        ),
    }
    merged.update(item or {})
    return merged


def _to_teacher_config(item: Dict[str, Any], cfg: Dict[str, Any]) -> TeacherConfig:
    item = _merge_global(item, cfg)
    return TeacherConfig(
        name=item["name"],
        model=item["model"],
        api_key=item.get("api_key", ""),
        base_url=item.get("base_url", ""),
        temperature=float(item.get("temperature", 0.3)),
        max_tokens=int(item.get("max_tokens", 4096)),
        timeout=float(item.get("timeout", 120.0)),
        max_retries=int(item.get("max_retries", 5)),
        enabled=bool(item.get("enabled", True)),
        system_prompt=item.get(
            "system_prompt",
            "You are an expert information extraction annotator in the agricultural and biological domain. "
            "Follow the requested schema and output format exactly. Do not add markdown fences or extra explanations.",
        ),
    )


def _build_multi_sample_teachers(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    if cfg.get("multi_sample_teachers"):
        return cfg["multi_sample_teachers"]

    ms = cfg.get("multi_sample", {}) or {}
    model = ms.get("model") or cfg.get("model")
    if not model:
        teachers = cfg.get("teachers", [])
        if teachers:
            model = teachers[0].get("model")

    if not model:
        return []

    temperatures = ms.get("temperatures", cfg.get("sample_temperatures", [0.2, 0.6, 1.0]))
    name_prefix = ms.get("name_prefix", "sample")

    result = []
    for temp in temperatures:
        result.append({
            "name": f"{name_prefix}_t{temp}",
            "model": model,
            "temperature": float(temp),
            "enabled": True,
        })
    return result


def load_teacher_pool(config_path: str, mode: str = "multi_teacher") -> List[TeacherClient]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if mode == "multi_sample":
        teacher_items = _build_multi_sample_teachers(cfg)
    else:
        teacher_items = cfg.get("teachers", [])

    clients: List[TeacherClient] = []

    for item in teacher_items:
        if not item.get("enabled", True):
            continue
        try:
            tc = _to_teacher_config(item, cfg)
            client = TeacherClient(tc)
            clients.append(client)
            logger.info("Loaded teacher: %s model=%s temp=%s", tc.name, tc.model, tc.temperature)
        except Exception as exc:
            logger.warning("Skip teacher %s: %s", item.get("name", "<unnamed>"), exc)

    if mode == "single_teacher" and not clients and cfg.get("model"):
        tc = _to_teacher_config(
            {
                "name": cfg.get("name", "single_teacher"),
                "model": cfg["model"],
                "temperature": cfg.get("temperature", 0.3),
            },
            cfg,
        )
        clients.append(TeacherClient(tc))

    if not clients:
        raise ValueError(f"No teacher loaded from {config_path} with mode={mode}")

    if mode in {"multi_teacher", "multi_sample"} and len(clients) < 2:
        raise ValueError(
            f"{mode} requires at least 2 teachers/samples, got {len(clients)}. "
            "Add more model entries or use mode=single_teacher for debugging."
        )

    return clients
