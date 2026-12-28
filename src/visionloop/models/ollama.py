"""OllamaModel: local or remote Ollama server via its OpenAI-compatible API.

Credentials: no API key is needed (defaults to "ollama"). Base URL comes from `base_url`,
`OLLAMA_BASE_URL`, `OLLAMA_HOST`, or http://localhost:11434/v1.
"""

import os

from .openai import OpenAIModel

DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"


def ollama_base_url(base_url=None):
    url = base_url or os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    return url


class OllamaModel(OpenAIModel):
    """An Ollama model (e.g. qwen3-vl:2b, llama3.2-vision) over Ollama's OpenAI-compatible API."""

    _max_tokens_key = "max_tokens"

    def __init__(self, model=None, base_url=None, api_key="ollama", timeout_s=120, detail="low"):
        super().__init__(
            model=model or os.environ.get("OLLAMA_MODEL") or "qwen3-vl:2b",
            api_key=api_key,
            base_url=ollama_base_url(base_url),
            timeout_s=timeout_s,
            detail=detail,
        )

    def __repr__(self):
        return "OllamaModel(model=%r, base_url=%r)" % (self.model, self.base_url)
