"""Object detection: which of a set of labels appear in a clip or a segment.

Detectors: LayaDetector (local), YoloDetector (local, CPU) and OpenAIDetector (OpenAI API), or
your own subclass of Detector. Each imports its dependencies only when built."""

from .base import Detector, Query
from .laya import LayaDetector
from .node import DetectionNode
from .openai import OpenAIDetector
from .yolo import YoloDetector

__all__ = ["Detector", "DetectionNode", "LayaDetector", "OpenAIDetector", "Query",
           "YoloDetector"]
