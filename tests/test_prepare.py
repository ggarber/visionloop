"""Models load when the graph is built (prepare), or lazily on first use: constructors load nothing.
No downloads: the loaders are faked."""

import sys
import threading
import types
import unittest
from unittest import mock

from PIL import Image

from visionloop import DetectionResult, Graph, MediaSegment
from visionloop.agent import AgentNode
from visionloop.detection import DetectionNode, Detector, LayaDetector, Query, YoloDetector
from visionloop.memory import Memory
from visionloop.models import HostedModel, Model
from visionloop.vision import VisionNode


class CountingModel(Model):
    """Counts prepare() loads; generate/chat load lazily like the real ones."""

    def __init__(self):
        self.loads = 0
        self._lock = threading.Lock()
        self.loaded = False

    def prepare(self):
        with self._lock:
            if not self.loaded:
                self.loads += 1
                self.loaded = True

    def generate(self, messages, **kw):
        self.prepare()
        return "described", {"prompt": 1, "new": 1, "s": 0.0}

    def chat(self, messages, **kw):
        self.prepare()
        return "Done.", [], {"s": 0.0}


class CountingDetector(Detector):
    def __init__(self):
        self.loads = 0

    def prepare(self):
        if not self.loads:
            self.loads += 1

    def detect(self, seg, query):
        self.prepare()
        return DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, seg.duration_s, segment=seg)


class CountingMemory(Memory):
    def __init__(self):
        self.loads = 0

    def prepare(self):
        if not self.loads:
            self.loads += 1

    def search(self, query, k=5):
        self.prepare()
        return []


def query():
    return Query(criteria={"person": "a person", "nothing": "nobody"}, targets=["person"])


class GraphPrepareTest(unittest.TestCase):
    def test_graph_prepares_every_model_once(self):
        model, detector, memory = CountingModel(), CountingDetector(), CountingMemory()
        g = Graph(
            [
                DetectionNode(query(), detector),
                AgentNode(model, "Watch.", memory=memory, memory_tools=False),
                VisionNode(model, "Describe."),
            ]
        )  # one model shared by two nodes
        try:
            self.assertEqual((model.loads, detector.loads, memory.loads), (1, 1, 1))
        finally:
            g.close(5)

    def test_prepare_false_stays_lazy_until_first_use(self):
        model = CountingModel()
        g = Graph([VisionNode(model, "Describe.")], prepare=False)
        self.assertEqual(model.loads, 0)
        seg = MediaSegment(
            0,
            "batch",
            0.0,
            4.0,
            frames=[Image.new("RGB", (32, 32))] * 4,
            times=[0.0, 1.0, 2.0, 3.0],
            duration_s=4.0,
            fps=1.0,
        )
        g.push(DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, 4.0, segment=seg))
        g.end(5)
        self.assertEqual(model.loads, 1)  # loaded by the first describe
        g.close(5)

    def test_a_second_graph_finds_everything_prepared(self):
        model = CountingModel()
        for _ in range(3):
            Graph([AgentNode(model, "Watch."), VisionNode(model, "Describe.")]).close(5)
        self.assertEqual(model.loads, 1)

    def test_duck_typed_models_without_prepare_still_work(self):
        class Plain:  # no prepare(): nothing to load
            def chat(self, messages, **kw):
                return "ok", [], {"s": 0.0}

        Graph([AgentNode(Plain(), "Watch.")]).close(5)

    def test_a_failing_prepare_raises_from_graph(self):
        class Broken(CountingDetector):
            def prepare(self):
                raise RuntimeError("no network")

        with self.assertRaises(RuntimeError):
            Graph([DetectionNode(query(), Broken())])


class ConstructorsLoadNothingTest(unittest.TestCase):
    def test_hosted_model(self):
        transformers = types.ModuleType("transformers")
        processor = mock.MagicMock()
        processor.tokenizer.convert_tokens_to_ids.return_value = 7
        processor.tokenizer.eos_token_id = 7
        processor.tokenizer.unk_token_id = 0
        transformers.AutoProcessor = mock.MagicMock()
        transformers.AutoProcessor.from_pretrained.return_value = processor
        transformers.AutoModelForImageTextToText = mock.MagicMock()
        torch = types.ModuleType("torch")
        torch.float32 = "float32"
        with mock.patch.dict(sys.modules, {"transformers": transformers, "torch": torch}):
            model = HostedModel("Qwen/Test", device="cpu")
            transformers.AutoProcessor.from_pretrained.assert_not_called()
            self.assertFalse(model.prepared)
            # one instance, prepared from several threads at once: loaded once
            threads = [threading.Thread(target=model.prepare) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            model.prepare()
        self.assertTrue(model.prepared)
        self.assertEqual(transformers.AutoModelForImageTextToText.from_pretrained.call_count, 1)
        self.assertEqual((model.device, model.gpu_name, model.stop_ids), ("cpu", "cpu", [7]))

    def test_laya_detector(self):
        laya = types.ModuleType("laya")
        laya.Agent = mock.MagicMock()
        torch = types.ModuleType("torch")
        with mock.patch.dict(sys.modules, {"laya": laya, "torch": torch}):
            detector = LayaDetector(device="cpu")
            laya.Agent.assert_not_called()
            detector.prepare()
            detector.prepare()
        laya.Agent.assert_called_once_with(vegaml=True, device="cpu")
        self.assertIs(detector.agent, laya.Agent.return_value)

    def test_yolo_detector_downloads_nothing_until_prepared(self):
        with mock.patch("visionloop.detection.yolo._fetch") as fetch:
            detector = YoloDetector()
            node = DetectionNode("person", detector)
            fetch.assert_not_called()
            with mock.patch.object(YoloDetector, "load") as load:
                g = Graph([node])
                load.assert_called_once_with()
                g.close(5)

    def test_detection_node_builds_its_default_detector_without_loading(self):
        with mock.patch("visionloop.detection.yolo._fetch") as fetch:
            node = DetectionNode("person")
        fetch.assert_not_called()
        self.assertIsInstance(node.detector, YoloDetector)

    def test_chroma_memory(self):
        try:
            import chromadb  # noqa: F401
        except ImportError:
            self.skipTest("chromadb isn't installed")
        from visionloop.memory import ChromaMemory

        with mock.patch("chromadb.EphemeralClient") as client:
            memory = ChromaMemory(collection="test-lazy")
            client.assert_not_called()
            embed = mock.MagicMock()
            memory.embedding_function = embed
            memory.prepare()
            memory.prepare()
        client.assert_called_once_with()
        embed.assert_called_once_with(["visionloop"])  # the embedding model is loaded once


if __name__ == "__main__":
    unittest.main()
