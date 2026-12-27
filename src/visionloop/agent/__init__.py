"""The agent: the AgentNode keeps the context of a stream and answers with tool calls; Context
holds and compacts that context; Tool / Toolset / @tool are what it can call. Its model is a
visionloop.models.Model."""

from .context import Context, llm_summarizer
from .node import AgentNode, graph_tools
from .tools import Tool, ToolContext, ToolResult, Toolset, tool

__all__ = [
    "AgentNode",
    "Context",
    "Tool",
    "ToolContext",
    "ToolResult",
    "Toolset",
    "graph_tools",
    "llm_summarizer",
    "tool",
]
