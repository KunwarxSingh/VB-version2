"""
LLM API client using Anthropic Claude (claude-haiku-4-5 — cheapest model).

Provider modes:
  "anthropic"       — Anthropic only (default)
  "anthropic+groq"  — Anthropic first; falls back to Groq on 429 / 529 errors
"""

import logging
import os
import time
from typing import List, Dict

import anthropic
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class OllamaClient:
    """Anthropic Claude client with optional Groq fallback. Class name kept for backward compatibility."""

    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        api_key: str = None,
        provider: str = "anthropic",
        groq_api_key: str = None,
        groq_model: str = "llama-3.1-8b-instant",
    ):
        self.model = model
        self.provider = provider
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        )

        self._groq_client = None
        self._groq_model = groq_model
        if provider == "anthropic+groq":
            try:
                from groq import Groq  # pip install groq
                self._groq_client = Groq(
                    api_key=groq_api_key or os.environ.get("GROQ_API_KEY", "")
                )
                logger.info(f"Groq fallback enabled (model: {groq_model})")
            except ImportError:
                logger.warning("groq package not installed; Groq fallback disabled. Run: pip install groq")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_anthropic(self, messages: List[Dict], temperature: float, max_tokens: int) -> str:
        system_messages = [m["content"] for m in messages if m["role"] == "system"]
        chat_messages = [m for m in messages if m["role"] != "system"]

        if not chat_messages:
            chat_messages = [{"role": "user", "content": "Begin the call."}]

        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": chat_messages,
        }
        if system_messages:
            kwargs["system"] = "\n".join(system_messages)
        if temperature is not None:
            kwargs["temperature"] = temperature

        last_err = None
        for attempt in range(2):
            try:
                response = self.client.messages.create(**kwargs, timeout=8.0)
                return response.content[0].text
            except anthropic.APITimeoutError:
                raise Exception("LLM timeout")
            except anthropic.APIStatusError as e:
                last_err = e
                if e.status_code in (429, 529):
                    if attempt < 1 and e.status_code == 529:
                        time.sleep(1.0)
                        continue
                    # Signal caller that this is a retriable failure
                    raise _AnthropicRetriableError(e.status_code, str(e))
                raise Exception(f"Anthropic API error: {str(e)}")
            except anthropic.APIError as e:
                raise Exception(f"Anthropic API error: {str(e)}")
        raise Exception(f"Anthropic API error after retries: {last_err}")

    def _call_groq(self, messages: List[Dict], temperature: float, max_tokens: int) -> str:
        # Groq uses the OpenAI-compatible format; system messages stay in the list.
        response = self._groq_client.chat.completions.create(
            model=self._groq_model,
            messages=messages,
            temperature=temperature if temperature is not None else 0.5,
            max_tokens=max_tokens,
            timeout=8.0,
        )
        return response.choices[0].message.content

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate(self, messages: List[Dict], temperature: float = 0.5, max_tokens: int = 250) -> str:
        try:
            return self._call_anthropic(messages, temperature, max_tokens)
        except _AnthropicRetriableError as e:
            if self._groq_client is not None:
                logger.warning(f"Anthropic {e.status_code} — falling back to Groq ({self._groq_model})")
                try:
                    return self._call_groq(messages, temperature, max_tokens)
                except Exception as groq_err:
                    logger.error(f"Groq fallback also failed: {groq_err}")
                    raise Exception(f"Both Anthropic and Groq failed. Last error: {groq_err}") from groq_err
            # No Groq fallback configured — propagate as a plain exception
            raise Exception(f"Anthropic API error ({e.status_code}): {e.detail}")

    def quick_decision(self, prompt: str, max_tokens: int = 20) -> str:
        """Short deterministic call for routing decisions."""
        return self.generate([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=max_tokens)


class _AnthropicRetriableError(Exception):
    """Internal sentinel: Anthropic returned 429 or 529 and the call can be retried on another provider."""
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)
