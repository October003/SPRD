"""Unified teacher client abstraction for SPRD multi-teacher pipeline.

Supports OpenAI-compatible APIs (DeepSeek, Qwen, GPT-compatible gateways, etc.)
through a shared TeacherClient.generate(prompt) interface.
"""

import copy
import os
import random
import time
import logging
import yaml
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from openai import OpenAI, APIError, RateLimitError, APITimeoutError

logger = logging.getLogger(__name__)


@dataclass
class TeacherConfig:
    name: str
    provider: str
    model: str
    api_key_env: str
    base_url: str
    temperature: float = 0.3
    max_tokens: int = 2048
    timeout: float = 120.0
    max_retries: int = 5
    system_prompt: str = "You are an expert information extraction annotator."
    enabled: bool = True


class TeacherClient:
    """Unified client for any OpenAI-compatible LLM API."""

    def __init__(self, cfg: TeacherConfig):
        self.cfg = cfg
        api_key = os.environ.get(cfg.api_key_env, "")
        if not api_key:
            raise ValueError(f"Missing API key env: {cfg.api_key_env}")
        self.client = OpenAI(api_key=api_key, base_url=cfg.base_url, timeout=cfg.timeout)
        self.total_tokens = 0
        self.total_calls = 0
        self.total_failures = 0

    def generate(
        self,
        prompt: str,
        temperature: float = None,
        max_tokens: int = None,
        system_prompt: str = None,
        max_retries: int = None,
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
                if resp.usage:
                    self.total_tokens += resp.usage.total_tokens
                self.total_calls += 1
                return text

            except RateLimitError as exc:
                last_error = exc
                wait = min(120, (2 ** attempt) * 5) + random.uniform(0, 1.5)
                logger.warning("[%s] Rate limited; waiting %.1fs", self.cfg.name, wait)
                time.sleep(wait)

            except APITimeoutError as exc:
                last_error = exc
                wait = min(60, (2 ** attempt) * 3) + random.uniform(0, 1.0)
                logger.warning("[%s] Timeout; waiting %.1fs", self.cfg.name, wait)
                time.sleep(wait)

            except APIError as exc:
                last_error = exc
                wait = min(60, (2 ** attempt) * 2) + random.uniform(0, 1.0)
                logger.warning("[%s] API error: %s; waiting %.1fs", self.cfg.name, exc, wait)
                if attempt == retries - 1:
                    break
                time.sleep(wait)

            except Exception as exc:
                last_error = exc
                wait = min(60, (2 ** attempt) * 2) + random.uniform(0, 1.0)
                logger.warning("[%s] Unexpected error: %s; waiting %.1fs", self.cfg.name, exc, wait)
                if attempt == retries - 1:
                    break
                time.sleep(wait)

        self.total_failures += 1
        raise RuntimeError(f"[{self.cfg.name}] Failed after {retries} retries: {last_error}") from last_error

    def get_stats(self) -> dict:
        return {
            "name": self.cfg.name,
            "provider": self.cfg.provider,
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "total_tokens": self.total_tokens,
            "total_calls": self.total_calls,
            "total_failures": self.total_failures,
        }


def _teacher_config_from_dict(tc: Dict[str, Any]) -> TeacherConfig:
    return TeacherConfig(
        name=tc["name"],
        provider=tc.get("provider", "openai"),
        model=tc["model"],
        api_key_env=tc["api_key_env"],
        base_url=tc.get("base_url", "https://api.openai.com/v1"),
        temperature=float(tc.get("temperature", 0.3)),
        max_tokens=int(tc.get("max_tokens", 2048)),
        timeout=float(tc.get("timeout", 120.0)),
        max_retries=int(tc.get("max_retries", 5)),
        system_prompt=tc.get("system_prompt", "You are an expert information extraction annotator."),
        enabled=bool(tc.get("enabled", True)),
    )


def _build_multi_sample_configs(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build multi-sample teachers from one or more base teachers and temperatures."""
    if cfg.get("multi_sample_teachers"):
        return cfg["multi_sample_teachers"]

    base_teachers = cfg.get("teachers", [])
    if not base_teachers:
        return []

    temperatures = cfg.get("sample_temperatures", cfg.get("temperatures", [0.2, 0.7, 1.0]))
    max_samples = int(cfg.get("num_samples", len(temperatures)))

    result = []
    # Use the first enabled base teacher by default.
    base = next((t for t in base_teachers if t.get("enabled", True)), base_teachers[0])
    for i, temp in enumerate(temperatures[:max_samples]):
        item = copy.deepcopy(base)
        item["name"] = f"{base.get('name', 'teacher')}_sample_{i}_t{temp}"
        item["temperature"] = float(temp)
        result.append(item)
    return result


def load_teacher_pool(config_path: str, mode: str = "multi_teacher") -> List[TeacherClient]:
    """Load teacher pool from YAML config.

    Supports:
      - mode=multi_teacher: cfg["teachers"] must yield at least 2 available clients
      - mode=multi_sample: cfg["multi_sample_teachers"] or clones of one base teacher
        with cfg["sample_temperatures"]
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if mode == "multi_sample":
        teacher_configs = _build_multi_sample_configs(cfg)
    else:
        teacher_configs = cfg.get("teachers", [])

    teachers: List[TeacherClient] = []

    for tc in teacher_configs:
        if not tc.get("enabled", True):
            logger.info("Skipping disabled teacher: %s", tc.get("name", "<unnamed>"))
            continue

        try:
            teacher_cfg = _teacher_config_from_dict(tc)
            client = TeacherClient(teacher_cfg)
            teachers.append(client)
            logger.info(
                "Loaded teacher: %s (%s, temp=%s)",
                teacher_cfg.name, teacher_cfg.model, teacher_cfg.temperature,
            )
        except KeyError as exc:
            logger.warning("Skipping malformed teacher config %s: missing %s", tc, exc)
        except ValueError as exc:
            logger.warning("Skipping teacher %s: %s", tc.get("name", "<unnamed>"), exc)

    if not teachers:
        raise ValueError(f"No teachers loaded from {config_path} (mode={mode})")

    if mode in {"multi_teacher", "multi_sample"} and len(teachers) < 2:
        raise ValueError(
            f"{mode} mode requires at least 2 available teachers/samples, got {len(teachers)}. "
            f"Check configs/teachers.yaml and API key environment variables."
        )

    logger.info("Loaded %s teachers (mode=%s)", len(teachers), mode)
    return teachers
