import random
import time
import logging
from typing import Optional

from openai import OpenAI, APIError, RateLimitError, APITimeoutError

logger = logging.getLogger(__name__)


class DeepSeekClient:
    """OpenAI-compatible DeepSeek client used by SPRD augmentation.

    The client intentionally exposes the same generate(prompt) interface as
    TeacherClient so augment_sprd.py can use either implementation.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api3.wlai.vip/v1",
        model: str = "deepseek-v3.2",
        timeout: float = 120.0,
        default_temperature: float = 0.8,
        default_max_tokens: int = 4096,
    ):
        if not api_key:
            raise ValueError("DeepSeekClient requires a non-empty api_key")
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model
        self.base_url = base_url
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.total_tokens = 0
        self.total_calls = 0
        self.total_failures = 0

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: str = "You are an expert information extraction annotator.",
        max_retries: int = 5,
    ) -> str:
        if not prompt or not str(prompt).strip():
            return ""

        temp = self.default_temperature if temperature is None else temperature
        tokens = self.default_max_tokens if max_tokens is None else max_tokens

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        last_error = None
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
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
                logger.warning("DeepSeek rate limited; waiting %.1fs (attempt %s/%s)", wait, attempt + 1, max_retries)
                time.sleep(wait)

            except APITimeoutError as exc:
                last_error = exc
                wait = min(60, (2 ** attempt) * 3) + random.uniform(0, 1.0)
                logger.warning("DeepSeek timeout; waiting %.1fs (attempt %s/%s)", wait, attempt + 1, max_retries)
                time.sleep(wait)

            except APIError as exc:
                last_error = exc
                wait = min(60, (2 ** attempt) * 2) + random.uniform(0, 1.0)
                logger.warning("DeepSeek API error: %s; waiting %.1fs (attempt %s/%s)", exc, wait, attempt + 1, max_retries)
                if attempt == max_retries - 1:
                    break
                time.sleep(wait)

            except Exception as exc:
                last_error = exc
                wait = min(60, (2 ** attempt) * 2) + random.uniform(0, 1.0)
                logger.warning("DeepSeek unexpected error: %s; waiting %.1fs (attempt %s/%s)", exc, wait, attempt + 1, max_retries)
                if attempt == max_retries - 1:
                    break
                time.sleep(wait)

        self.total_failures += 1
        raise RuntimeError(f"DeepSeek generation failed after {max_retries} retries: {last_error}") from last_error

    def get_stats(self) -> dict:
        return {
            "name": "deepseek",
            "model": self.model,
            "base_url": self.base_url,
            "total_tokens": self.total_tokens,
            "total_calls": self.total_calls,
            "total_failures": self.total_failures,
        }
