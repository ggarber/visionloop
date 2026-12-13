"""Models the VisionNode and the AgentNode share: `Model` is the interface, `HostedModel` runs
Qwen3.5 in this process, `OpenAIModel` calls OpenAI (or any OpenAI-compatible server).

The implementations import their heavy dependencies (torch, httpx) only when built."""

from .base import Model
from .hosted import HostedModel, own_turn, parse_tool_calls
from .openai import OpenAIModel, openai_credentials

__all__ = ["HostedModel", "Model", "OpenAIModel", "openai_credentials", "own_turn", "parse_tool_calls"]
