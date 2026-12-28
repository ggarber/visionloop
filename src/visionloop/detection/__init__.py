"""Object detection: which of a set of labels appear in a clip or a segment.

Detectors: LayaDetector (local), TevDetector (local or OpenAI-compatible API), YoloDetector
(local, CPU), JevDetector (Jev /v1/systemone API), and OpenAIDetector (OpenAI API), or your own
subclass of Detector. Each imports its dependencies only when built."""

from .base import Detector, Query
from .jev import JevDetector
from .laya import LayaDetector
from .node import DetectionNode
from .openai import OpenAIDetector
from .tev import TevDetector
from .yolo import YoloDetector

__all__ = [
    "Detector",
    "DetectionNode",
    "JevDetector",
    "LayaDetector",
    "OpenAIDetector",
    "Query",
    "TevDetector",
    "YoloDetector",
]
