"""Unified teacher client abstraction for SPRD multi-teacher pipeline.

Supports any OpenAI-compatible API (DeepSeek, Qwen, GPT, etc.)
via a single TeacherClient class driven by config.
"""

import os
import time
import logging
import yaml
from dataclasses import dataclass, field
from typing import List, Optional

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


class TeacherClient:
    """Unified client for any OpenAI-compatible LLM API."""

    def __init__(self, cfg: TeacherConfig):
        self.cfg = cfg
        api_key = os.environ.get(cfg.api_key_env, "")
        if not api_key:
            raise ValueError(f"Missing API key env: {cfg.api_key_env}")
        self.client = OpenAI(api_key=api_key, base_url=cfg.base_url)
        self.total_tokens = 0
        self.total_calls = 0

    def generate(self, prompt: str, temperature: float = None,
                 max_tokens: int = None, max_retries: int = 5) -> str:
        temp = temperature if temperature is not None else self.cfg.temperature
        tokens = max_tokens if max_tokens is not None else self.cfg.max_tokens

        messages = [
            {"role": "system", "content": "You are an expert information extraction annotator."},
            {"role": "user", "content": prompt},
        ]

        for attempt in range(max_retries):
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
            except RateLimitError:
                wait = 2 ** attempt * 5
                logger.warning(f"[{self.cfg.name}] Rate limited, waiting {wait}s")
                time.sleep(wait)
            except APITimeoutError:
                wait = 2 ** attempt * 3
                logger.warning(f"[{self.cfg.name}] Timeout, waiting {wait}s")
                time.sleep(wait)
            except APIError as e:
                logger.error(f"[{self.cfg.name}] API error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt * 2)
                else:
                    raise
        raise RuntimeError(f"[{self.cfg.name}] Failed after {max_retries} retries")

    def get_stats(self) -> dict:
        return {
            "name": self.cfg.name,
            "model": self.cfg.model,
            "total_tokens": self.total_tokens,
            "total_calls": self.total_calls,
        }


def load_teacher_pool(config_path: str, mode: str = "multi_teacher") -> List[TeacherClient]:
    """Load teacher pool from YAML config.

    Args:
        config_path: Path to teachers.yaml
        mode: "multi_teacher" (different models) or "multi_sample" (same model, different temps)

    Returns:
        List of TeacherClient instances
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if mode == "multi_sample":
        teacher_configs = cfg.get("multi_sample_teachers", cfg.get("teachers", []))
    else:
        teacher_configs = cfg.get("teachers", [])

    teachers = []
    for tc in teacher_configs:
        try:
            client = TeacherClient(TeacherConfig(
                name=tc["name"],
                provider=tc.get("provider", "openai"),
                model=tc["model"],
                api_key_env=tc["api_key_env"],
                base_url=tc.get("base_url", "https://api.openai.com/v1"),
                temperature=tc.get("temperature", 0.3),
                max_tokens=tc.get("max_tokens", 2048),
            ))
            teachers.append(client)
            logger.info(f"Loaded teacher: {tc['name']} ({tc['model']}, temp={tc.get('temperature', 0.3)})")
        except ValueError as e:
            logger.warning(f"Skipping teacher {tc['name']}: {e}")

    if not teachers:
        raise ValueError(f"No teachers loaded from {config_path} (mode={mode})")

    if mode == "multi_teacher" and len(teachers) < 2:
        raise ValueError(f"multi_teacher mode requires at least 2 available teachers, got {len(teachers)}. "
                         f"Check API keys in configs/teachers.yaml.")

    logger.info(f"Loaded {len(teachers)} teachers (mode={mode})")
    return teachers
