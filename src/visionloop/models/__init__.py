"""Models the VisionNode and the AgentNode share: `Model` is the interface, `HostedModel` runs
Qwen3.5 in this process, `OpenAIModel` calls OpenAI (or any OpenAI-compatible server),
`OllamaModel` calls Ollama, `GeminiModel` calls Google Gemini, and `AnthropicModel` calls
Anthropic Claude.

The implementations import their heavy dependencies (torch, httpx) only when built."""

from .anthropic import AnthropicModel, anthropic_credentials
from .base import Model
from .gemini import GeminiModel, gemini_credentials
from .hosted import CosmosModel, HostedModel, own_turn, parse_tool_calls
from .ollama import OllamaModel, ollama_base_url
from .openai import OpenAIModel, openai_credentials

__all__ = [
    "AnthropicModel",
    "CosmosModel",
    "GeminiModel",
    "HostedModel",
    "Model",
    "OllamaModel",
    "OpenAIModel",
    "anthropic_credentials",
    "gemini_credentials",
    "ollama_base_url",
    "openai_credentials",
    "own_turn",
    "parse_tool_calls",
]
