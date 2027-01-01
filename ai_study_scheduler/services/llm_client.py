"""LangChain LLM client wrapper for Agnes AI (Agnes 3.0 Flash) and compatible endpoints."""

from __future__ import annotations

import json
import os
import re
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from config.settings import settings

T = TypeVar("T", bound=BaseModel)


def _sanitize_no_proxy() -> None:
    """Fix bracketed IPv6 NO_PROXY entries ('[::1]') on Windows for httpx."""
    for key in ("NO_PROXY", "no_proxy"):
        val = os.environ.get(key)
        if val:
            fixed = re.sub(r"\[([0-9a-fA-F:.]+)\]", r"\1", val)
            if fixed != val:
                os.environ[key] = fixed


def extract_json_payload(raw_text: str) -> Any:
    """Extract JSON object or array from an LLM response, stripping markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


class LLMClient:
    """Thin wrapper around LangChain chat models with structured JSON parsing."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        provider: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.provider = (provider or settings.llm_provider or "openai").strip().lower()
        self.base_url = (base_url or settings.llm_base_url or "").strip() or None
        self.model = (model or settings.llm_model or "agnes/agnes-3.0-flash").strip()
        self.api_key = (api_key if api_key is not None else settings.llm_api_key) or "sk-none"
        self.temperature = settings.llm_temperature if temperature is None else temperature
        self.max_tokens = settings.llm_max_tokens if max_tokens is None else max_tokens
        self._chat_model = None

    def is_configured(self) -> bool:
        """Return True if an endpoint or non-placeholder API key is configured."""
        placeholder = {"", "your-api-key-here", "sk-none", "none", "dummy"}
        return bool(self.base_url) or (self.api_key.lower() not in placeholder)

    def _get_chat_model(self):
        if self._chat_model is not None:
            return self._chat_model
        _sanitize_no_proxy()
        if self.provider in ("openai", "auto", "agnes", "openai-compatible"):
            from langchain_openai import ChatOpenAI

            kwargs: dict[str, Any] = {
                "timeout": 45,
                "max_retries": 0,
                "model": self.model,
                "api_key": self.api_key,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._chat_model = ChatOpenAI(**kwargs)
        else:
            from langchain.chat_models import init_chat_model

            self._chat_model = init_chat_model(
                model=self.model,
                model_provider=self.provider,
                api_key=self.api_key,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        return self._chat_model

    def invoke_text(self, system_prompt: str, user_prompt: str) -> str:
        """Invoke the LLM and return plain text."""
        chat = self._get_chat_model()
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = chat.invoke(messages)
        content = getattr(response, "content", response)
        if isinstance(content, list):
            parts = [
                p.get("text", "") if isinstance(p, dict) else str(p) for p in content
            ]
            return "\n".join(parts).strip()
        return str(content).strip()

    def invoke_structured(
        self, system_prompt: str, user_prompt: str, schema: type[T]
    ) -> T:
        """Invoke the LLM and validate the response into a Pydantic model."""
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        augmented_system = (
            f"{system_prompt}\n\n"
            "Respond ONLY with valid JSON matching this schema:\n"
            f"{schema_json}"
        )
        raw = self.invoke_text(augmented_system, user_prompt)
        payload = extract_json_payload(raw)
        return schema.model_validate(payload)


default_llm_client = LLMClient()
