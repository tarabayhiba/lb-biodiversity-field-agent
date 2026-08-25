"""LLM client for the orchestrating agent — talks to a local Ollama server
serving the orchestrator model (ARCHITECTURE.md Tool 5: Qwen2.5-7B-Instruct
by default), kept separate from Tool 2's extractor checkpoint/process.

`LLMClient` is a Protocol so agent/react_loop.py can be tested against a
scripted fake without a real Ollama server running.
"""

from __future__ import annotations

from typing import Protocol

import requests

DEFAULT_MODEL = "qwen2.5:7b-instruct"
DEFAULT_HOST = "http://localhost:11434"


class LLMClientError(Exception):
    pass


class LLMClient(Protocol):
    def complete(self, messages: list[dict]) -> str: ...


class OllamaClient:
    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST, timeout: float = 120.0):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def complete(self, messages: list[dict]) -> str:
        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                json={"model": self.model, "messages": messages, "stream": False},
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMClientError(
                f"could not reach Ollama at {self.host} (model={self.model!r}): {exc}. "
                f"Is `ollama serve` running and has the model been pulled (`ollama pull {self.model}`)?"
            ) from exc

        data = resp.json()
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise LLMClientError(f"unexpected Ollama response shape: {data!r}") from exc
