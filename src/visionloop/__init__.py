"""VisionLoop, a small framework for vision agents: nodes connected over pub/sub that turn media into
detections, descriptions, context and tool calls. See README.md."""

from .data import (
    BATCH,
    REALTIME,
    AgentResult,
    Begin,
    ContextUpdate,
    DetectionResult,
    End,
    Error,
    Event,
    MediaSegment,
    ReleasedSegment,
    ToolRequest,
    ToolResponse,
    VisionResult,
    fmt_time,
)
from .graph import Graph, Node

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("visionloop")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "BATCH",
    "REALTIME",
    "AgentResult",
    "Begin",
    "ContextUpdate",
    "DetectionResult",
    "End",
    "Error",
    "Event",
    "Graph",
    "MediaSegment",
    "Node",
    "ReleasedSegment",
    "ToolRequest",
    "ToolResponse",
    "VisionResult",
    "fmt_time",
]
