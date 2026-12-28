"""Unit tests for DetectionNode and objects_query."""

import os
import tempfile
import unittest

from PIL import Image

from visionloop import AgentResult, ContextUpdate, DetectionResult, Error, Graph, MediaSegment, VisionResult
from visionloop.agent import AgentNode
from visionloop.detection import DetectionNode, Detector, Query
from visionloop.detection.node import OBJECTS_THRESHOLD, objects_query
from visionloop.media import DecodeError
from visionloop.models import Model
from visionloop.vision import VisionNode


class StubDetector(Detector):
    def __init__(self, probability=0.9, fail=False):
        self.probability = probability
        self.fail = fail
        self.calls = []
        self.prepared = False

    def prepare(self):
        self.prepared = True

    def detect(self, segment, query):
        self.calls.append((segment.index, query))
        if self.fail:
            raise RuntimeError("detector down")
        label = query.targets[0]
        return DetectionResult(
            self.probability >= query.threshold,
            self.probability,
            {label: self.probability},
            list(query.targets),
            {},
            segment.duration_s,
            list(segment.times),
        )


def decoded_segment(index=0, fps=2.0, max_count=32, max_px=512):
    seg = MediaSegment(
        index,
        "realtime",
        index * 4.0,
        (index + 1) * 4.0,
        frames=[Image.new("RGB", (32, 32))] * 4,
        times=[0.0, 1.0, 2.0, 3.0],
        duration_s=4.0,
        fps=fps,
    )
    seg._decoded[(fps, max_count, max_px)] = seg
    return seg


class ObjectsQueryTest(unittest.TestCase):
    def test_from_comma_separated_string(self):
        q = objects_query("person, dog")
        self.assertEqual(q.criteria, {"person": "person", "dog": "dog"})
        self.assertEqual(q.targets, ["person", "dog"])
        self.assertEqual(q.threshold, OBJECTS_THRESHOLD)

    def test_from_list_with_custom_threshold(self):
        q = objects_query(["car", "bike"], threshold=0.75)
        self.assertEqual(q.targets, ["car", "bike"])
        self.assertEqual(q.threshold, 0.75)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            objects_query("")
        with self.assertRaises(ValueError):
            objects_query([])


class DetectionNodeTest(unittest.TestCase):
    def test_query_threshold_override_does_not_mutate_original(self):
        original = Query(criteria={"person": "person", "nothing": "none"}, targets=["person"], threshold=0.5)
        node = DetectionNode(StubDetector(), original, threshold=0.8, name="custom-detect")
        self.assertEqual(original.threshold, 0.5)
        self.assertEqual(node.query.threshold, 0.8)
        self.assertEqual(node.objects, ["person"])
        self.assertEqual(node.name, "custom-detect")

    def test_publishes_detection_with_segment_and_timing(self):
        det = StubDetector(probability=0.85)
        node = DetectionNode(det, "person, dog", threshold=0.5)
        g = Graph([node])
        results = []
        g.subscribe(DetectionResult, results.append)
        seg = decoded_segment(0)
        g.push(seg)
        g.close(5)

        self.assertTrue(det.prepared)
        self.assertEqual(len(results), 1)
        self.assertIs(results[0].segment, seg)
        self.assertTrue(results[0].detected)
        self.assertIn("detect_s", seg.timings)
        self.assertEqual(len(det.calls), 1)

    def test_disabled_skips_detection(self):
        det = StubDetector()
        node = DetectionNode(det, "person")
        node.enabled = False
        g = Graph([node])
        results = []
        g.subscribe(DetectionResult, results.append)
        g.push(decoded_segment(0))
        g.close(5)

        self.assertEqual(results, [])
        self.assertEqual(det.calls, [])

    def test_detector_failure_publishes_error(self):
        node = DetectionNode(StubDetector(fail=True), "person")
        g = Graph([node])
        errors = []
        g.subscribe(Error, errors.append)
        seg = decoded_segment(2)
        g.push(seg)
        g.close(5)

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].node, "DetectionNode")
        self.assertIs(errors[0].segment, seg)
        self.assertIn("detector down", errors[0].message)

    def test_bad_video_publishes_decode_error(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"not a valid mp4")
            bad_path = f.name
        try:
            node = DetectionNode(StubDetector(), "person")
            g = Graph([node])
            errors = []
            g.subscribe(Error, errors.append)
            seg = MediaSegment(0, "realtime", 0.0, 4.0, path=bad_path)
            g.push(seg)
            g.close(5)

            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0].exception, DecodeError)
            self.assertIs(errors[0].segment, seg)
        finally:
            os.remove(bad_path)

    def test_bounding_boxes_propagated_and_toggled(self):
        class BoxDetector(Detector):
            def detect(self, segment, query):
                return DetectionResult(
                    True,
                    0.9,
                    {"person": 0.9, "nothing": 0.1},
                    ["person"],
                    {
                        "boxes": [
                            {"label": "person", "confidence": 0.7, "box": [1, 2, 3, 4], "time": 0.0},
                            {"label": "person", "confidence": 0.9, "box": [10, 20, 30, 40], "time": 1.0},
                        ]
                    },
                    segment.duration_s,
                    list(segment.times),
                )

        g1 = Graph([DetectionNode(BoxDetector(), "person")])
        out1 = []
        g1.subscribe(DetectionResult, out1.append)
        g1.push(decoded_segment(0))
        g1.close(5)
        self.assertTrue(out1[0].detect_bounding_box)
        self.assertEqual(len(out1[0].boxes), 2)
        self.assertEqual(out1[0].objects()[0]["box"], [10, 20, 30, 40])

        g2 = Graph([DetectionNode(BoxDetector(), "person", detect_bounding_box=False)])
        out2 = []
        g2.subscribe(DetectionResult, out2.append)
        g2.push(decoded_segment(0))
        g2.close(5)
        self.assertFalse(out2[0].detect_bounding_box)
        self.assertEqual(out2[0].boxes, [])
        self.assertIsNone(out2[0].objects()[0]["box"])


class StubModel(Model):
    def __init__(self):
        self.described = []
        self.prompts = []

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        self.described.append(len(frames))
        return "person walking", {"prompt": 1, "new": 1, "s": 0.0}

    def chat(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return "Summary.", [], {"s": 0.0}


class SelectiveDetector(Detector):
    """Detects only segments whose index is in `hits`."""

    def __init__(self, hits):
        self.hits = set(hits)

    def detect(self, segment, query):
        p = 0.9 if segment.index in self.hits else 0.1
        label = query.targets[0]
        return DetectionResult(
            p >= query.threshold,
            p,
            {label: p},
            list(query.targets),
            {},
            segment.duration_s,
            list(segment.times),
        )


def collect_events(graph, *types):
    out = []
    for t in types:
        graph.subscribe(t, out.append)
    return out


class GraphCombinationsTest(unittest.TestCase):
    def test_detection_only(self):
        g = Graph([DetectionNode(SelectiveDetector({0}), "person")])
        events = collect_events(g, DetectionResult, VisionResult, AgentResult)
        g.push(decoded_segment(0))
        g.push(decoded_segment(1))
        g.close(5)

        self.assertEqual([type(e) for e in events], [DetectionResult, DetectionResult])
        self.assertEqual([e.detected for e in events], [True, False])

    def test_detection_and_vision_without_agent(self):
        model = StubModel()
        g = Graph(
            [
                DetectionNode(SelectiveDetector({1}), "person"),
                VisionNode(model, "Describe.", skip_if_busy=False),
            ]
        )
        events = collect_events(g, DetectionResult, VisionResult, AgentResult)
        g.push(decoded_segment(0))
        g.push(decoded_segment(1))
        g.close(5)

        dets = [e for e in events if isinstance(e, DetectionResult)]
        vis = [e for e in events if isinstance(e, VisionResult)]
        agents = [e for e in events if isinstance(e, AgentResult)]
        self.assertEqual(len(dets), 2)
        self.assertEqual(len(vis), 1)
        self.assertEqual(vis[0].segment.index, 1)
        self.assertEqual(vis[0].text, "person walking")
        self.assertEqual(agents, [])

    def test_detection_and_agent_without_vision(self):
        model = StubModel()
        g = Graph(
            [
                DetectionNode(SelectiveDetector({0}), "person"),
                AgentNode(model, "Watch.", events=(DetectionResult,)),
            ]
        )
        events = collect_events(g, DetectionResult, VisionResult, ContextUpdate, AgentResult)
        g.push(decoded_segment(0))
        g.push(decoded_segment(1))
        g.close(5)

        self.assertEqual(model.described, [])
        self.assertEqual([e for e in events if isinstance(e, VisionResult)], [])
        updates = [e for e in events if isinstance(e, ContextUpdate)]
        results = [e for e in events if isinstance(e, AgentResult)]
        self.assertEqual(len(updates), 2)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "Summary.")
        self.assertIn("<detection", model.prompts[0])

    def test_detection_vision_and_agent(self):
        model = StubModel()
        g = Graph(
            [
                DetectionNode(SelectiveDetector({0}), "person"),
                VisionNode(model, "Describe.", skip_if_busy=False),
                AgentNode(model, "Watch."),
            ]
        )
        events = collect_events(g, DetectionResult, VisionResult, ContextUpdate, AgentResult)
        g.push(decoded_segment(0))
        g.push(decoded_segment(1))
        g.close(5)

        self.assertEqual(len(model.described), 1)
        updates = [e for e in events if isinstance(e, ContextUpdate)]
        results = [e for e in events if isinstance(e, AgentResult)]
        self.assertEqual(len(updates), 1)
        self.assertEqual(len(results), 1)
        self.assertIn("<perception", model.prompts[0])

    def test_vision_and_agent_without_detector(self):
        model = StubModel()
        g = Graph([VisionNode(model, "Describe.", skip_if_busy=False), AgentNode(model, "Watch.")])
        events = collect_events(g, VisionResult, ContextUpdate, AgentResult)
        seg0 = decoded_segment(0)
        # Raw MediaSegment without a DetectionNode is ignored by VisionNode & AgentNode
        g.push(decoded_segment(1))
        # Upstream DetectionResult is described by VisionNode and summarized by AgentNode
        g.push(DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, 4.0, [0.0], segment=seg0))
        g.close(5)

        vis = [e for e in events if isinstance(e, VisionResult)]
        results = [e for e in events if isinstance(e, AgentResult)]
        self.assertEqual(len(vis), 1)
        self.assertEqual(vis[0].segment.index, 0)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "Summary.")

    def test_agent_only_without_detector_or_vision(self):
        model = StubModel()
        g = Graph([AgentNode(model, "Watch.", events=(VisionResult, DetectionResult))])
        events = collect_events(g, ContextUpdate, AgentResult)
        seg0 = decoded_segment(0)
        g.push(DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, 4.0, [0.0], segment=seg0))
        g.push(VisionResult("person walking", segment=seg0))
        g.close(5)

        updates = [e for e in events if isinstance(e, ContextUpdate)]
        results = [e for e in events if isinstance(e, AgentResult)]
        self.assertEqual(len(updates), 2)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "Summary.")
        self.assertIn("person walking", model.prompts[0])

    def test_agent_only_without_detections_skips_llm(self):
        model = StubModel()
        g = Graph([AgentNode(model, "Watch.")])
        results = collect_events(g, AgentResult)
        g.push(decoded_segment(0))
        g.close(5)

        self.assertEqual(model.prompts, [])
        self.assertEqual(results, [])

    def test_shorthand_and_swapped_args(self):
        node = DetectionNode(["person", "dog"])
        self.assertEqual(node.objects, ["person", "dog"])
        with self.assertRaises(TypeError):
            DetectionNode("person", StubDetector())


if __name__ == "__main__":
    unittest.main()
