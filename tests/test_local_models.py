"""Optional tests against real local models (Qwen3.5 via HostedModel, YOLOv4-tiny via YoloDetector).

Skipped by default so `make test` stays fast and needs no weights or GPU. Run with:

    VISIONLOOP_TEST_MODELS=1 uv run python -m unittest discover tests
    make test-models

Set VISIONLOOP_TEST_MODEL to override the default Qwen checkpoint (Qwen/Qwen3.5-0.8B).
"""

import os
import unittest

from PIL import Image

from visionloop import AgentResult, DetectionResult, Graph, MediaSegment, VisionResult
from visionloop.agent import AgentNode
from visionloop.detection import LayaDetector, Query, TevDetector, YoloDetector
from visionloop.models import HostedModel
from visionloop.vision import VisionNode

RUN_MODELS = os.environ.get("VISIONLOOP_TEST_MODELS", "").lower() in ("1", "true", "yes")
MODEL_ID = os.environ.get("VISIONLOOP_TEST_MODEL", "Qwen/Qwen3.5-0.8B")


@unittest.skipUnless(RUN_MODELS, "set VISIONLOOP_TEST_MODELS=1 to run local model tests")
class HostedModelLocalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = HostedModel(MODEL_ID)
        cls.model.prepare()

    def test_prepare_loads_model(self):
        self.assertTrue(self.model.prepared)
        self.assertIn(self.model.device, ("cuda", "mps", "cpu"))
        self.assertTrue(self.model.stop_ids)

    def test_chat_returns_text(self):
        content, calls, stats = self.model.chat(
            [{"role": "user", "content": "Reply with just the word: hello."}],
            max_new_tokens=32,
        )
        self.assertTrue(content.strip())
        self.assertEqual(calls, [])
        self.assertGreater(stats["new"], 0)

    def test_chat_tool_call(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "send_alert",
                    "description": "Send an alert message to the owner.",
                    "parameters": {
                        "type": "object",
                        "properties": {"message": {"type": "string"}},
                        "required": ["message"],
                    },
                },
            }
        ]
        _, calls, stats = self.model.chat(
            [
                {
                    "role": "system",
                    "content": "You are a security assistant. Always use the send_alert tool when asked to alert.",
                },
                {"role": "user", "content": "Alert the owner with the message: Motion detected."},
            ],
            tools=tools,
            max_new_tokens=128,
        )
        self.assertGreater(stats["new"], 0)
        self.assertTrue(calls, "expected Qwen to emit a tool call")
        self.assertEqual(calls[0]["name"], "send_alert")
        self.assertIsInstance(calls[0]["arguments"], dict)

    def test_describe_frames(self):
        frames = [Image.new("RGB", (64, 64), (220, 30, 30)) for _ in range(2)]
        text, stats = self.model.describe(
            frames,
            1.0,
            "Describe the visual content briefly.",
            "What color are these frames?",
            max_new_tokens=32,
        )
        self.assertTrue(text.strip())
        self.assertGreater(stats["new"], 0)

    def test_graph_vision_and_agent_share_model(self):
        frames = [Image.new("RGB", (64, 64), (30, 100, 220)) for _ in range(2)]
        seg = MediaSegment(0, "live", 0.0, 2.0, frames=frames, fps=1.0)
        det = DetectionResult(
            detected=True,
            probability=0.9,
            label_probabilities={"person": 0.9, "nothing": 0.1},
            targets=["person"],
            answers={},
            duration_s=2.0,
            segment=seg,
        )

        vision_results = []
        agent_results = []
        graph = Graph(
            [
                VisionNode(self.model, "Describe the color of the scene in one short sentence.", max_new_tokens=32),
                AgentNode(self.model, "Summarize the camera timeline in one short sentence.", max_new_tokens=48),
            ]
        )
        graph.subscribe(VisionResult, vision_results.append)
        graph.subscribe(AgentResult, agent_results.append)
        graph.publish(det)
        graph.close(120)

        self.assertEqual(len(vision_results), 1)
        self.assertTrue(vision_results[0].text.strip())
        self.assertEqual(len(agent_results), 1)
        self.assertTrue(agent_results[0].text.strip())


@unittest.skipUnless(RUN_MODELS, "set VISIONLOOP_TEST_MODELS=1 to run local model tests")
class YoloDetectorLocalTest(unittest.TestCase):
    def test_prepare_and_detect_blank_frame(self):
        detector = YoloDetector()
        detector.prepare()
        seg = MediaSegment(0, "live", 0.0, 1.0, frames=[Image.new("RGB", (64, 64), "gray")], fps=1.0)
        query = Query(criteria={"person": "person", "nothing": "none"}, targets=["person"], threshold=0.5)
        result = detector.detect(seg, query)
        self.assertIn("person", result.label_probabilities)
        self.assertIn("nothing", result.label_probabilities)
        self.assertFalse(result.detected)


@unittest.skipUnless(RUN_MODELS, "set VISIONLOOP_TEST_MODELS=1 to run local model tests")
class LayaDetectorLocalTest(unittest.TestCase):
    def test_prepare_and_detect_blank_frame(self):
        detector = LayaDetector(frames=2, cell_px=256)
        detector.prepare()
        seg = MediaSegment(0, "live", 0.0, 2.0, frames=[Image.new("RGB", (64, 64), "gray")] * 2, fps=1.0)
        query = Query(
            criteria={"person": "A person is visible.", "nothing": "No person."}, targets=["person"], threshold=0.5
        )
        result = detector.detect(seg, query)
        self.assertIn("person", result.label_probabilities)
        self.assertIn("nothing", result.label_probabilities)


@unittest.skipUnless(RUN_MODELS, "set VISIONLOOP_TEST_MODELS=1 to run local model tests")
class TevDetectorLocalTest(unittest.TestCase):
    def test_prepare_and_detect_blank_frame(self):
        detector = TevDetector(frames=2, cell_px=256)
        detector.prepare()
        seg = MediaSegment(0, "live", 0.0, 2.0, frames=[Image.new("RGB", (64, 64), "gray")] * 2, fps=1.0)
        query = Query(
            criteria={"person": "A person is visible.", "nothing": "No person."}, targets=["person"], threshold=0.5
        )
        result = detector.detect(seg, query)
        self.assertIn("person", result.label_probabilities)
        self.assertIn("nothing", result.label_probabilities)
