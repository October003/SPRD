import time
import logging
from typing import Optional
from openai import OpenAI, APIError, RateLimitError, APITimeoutError

logger = logging.getLogger(__name__)


class DeepSeekClient:
    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com", model: str = "deepseek-chat"):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.total_tokens = 0
        self.total_calls = 0

    def generate(self, prompt: str, temperature: float = 0.8, max_tokens: int = 4096,
                 system_prompt: str = "You are a helpful assistant.", max_retries: int = 5) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                text = resp.choices[0].message.content.strip()
                if resp.usage:
                    self.total_tokens += resp.usage.total_tokens
                self.total_calls += 1
                return text
            except RateLimitError:
                wait = 2 ** attempt * 5
                logger.warning(f"Rate limited, waiting {wait}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
            except APITimeoutError:
                wait = 2 ** attempt * 3
                logger.warning(f"Timeout, waiting {wait}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
            except APIError as e:
                logger.error(f"API error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt * 2)
                else:
                    raise
        raise RuntimeError(f"Failed after {max_retries} retries")

    def get_stats(self) -> dict:
        return {"total_tokens": self.total_tokens, "total_calls": self.total_calls}
