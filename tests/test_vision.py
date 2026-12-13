"""The VisionNode describes in the background: a segment detected while a description is in progress
is skipped (with a warning), and End waits for the description so the AgentNode sees it. Fake slow
models, no GPU."""

import threading
import time
import unittest

from PIL import Image

from visionloop import AgentResult, DetectionResult, End, Error, Graph, MediaSegment, Node, VideoClip, VisionResult
from visionloop.agent import AgentNode
from visionloop.models import Model
from visionloop.utils import MinInterval, SkipIfBusy
from visionloop.vision import VisionNode


class SlowDescriber(Model):
    """describe() sleeps `seconds`; chat() answers with the timeline it was given."""

    def __init__(self, seconds=0.3, fail=False):
        self.seconds = seconds
        self.fail = fail
        self.described = []
        self.threads = set()
        self.timeline = None

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        self.threads.add(threading.current_thread().name)
        time.sleep(self.seconds)
        if self.fail:
            raise RuntimeError("model down")
        self.described.append(prompt)
        return "a person walks (%d)" % len(self.described), {"prompt": 1, "new": 1, "s": self.seconds}

    def chat(self, messages, **kw):
        self.timeline = messages[-1]["content"]
        return "Done.", [], {"s": 0.0}


def detection(i, seconds=4.0):
    seg = MediaSegment(i, "realtime", i * seconds, (i + 1) * seconds)
    clip = VideoClip([Image.new("RGB", (32, 32))] * 4, [0.0, 1.0, 2.0, 3.0], seconds, 1.0, segment=seg)
    return DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, seconds, segment=seg, clip=clip)


class Recorder(Node):
    def __init__(self, log):
        self.log = log

    def setup(self):
        self.subscribe(DetectionResult, lambda d: self.log.append(("detection", d.segment.index)))
        self.subscribe(VisionResult, lambda v: self.log.append(("vision", v.segment.index)))
        self.subscribe(End, lambda e: self.log.append(("end", None)))


class VisionNodeBackgroundTest(unittest.TestCase):
    def test_describes_in_the_background_and_skips_while_busy(self):
        model, log = SlowDescriber(0.4), []
        vision = VisionNode(model, "Describe.")
        g = Graph([Recorder(log), vision])
        with self.assertLogs("visionloop.vision.node", "WARNING") as logs:
            g.push(detection(0))
            g.push(detection(1))         # arrives while #0 is being described: skipped
            g.end(10)
        g.close(5)
        # the graph didn't wait for the description: #1's detection was handled before #0's result
        self.assertEqual(log, [("detection", 0), ("detection", 1), ("vision", 0), ("end", None)])
        self.assertEqual(len(model.described), 1)
        self.assertEqual(vision.skipped, 1)
        self.assertEqual(logs.output, [
            "WARNING:visionloop.vision.node:VisionNode skipped segment #1 (00:04-00:08): "
            "still describing segment #0 (00:00-00:04)"])
        self.assertNotIn(threading.main_thread().name, model.threads)   # describe ran on a worker thread

    def test_end_waits_for_the_description_so_the_agent_sees_it(self):
        model, answers = SlowDescriber(0.3), []
        agent = AgentNode(model, "Watch.")
        g = Graph([agent, VisionNode(model, "Describe.")])
        g.subscribe(AgentResult, answers.append)
        g.push(detection(0))
        g.end(10)                     # End is queued right after: it must wait for the description
        g.close(5)
        self.assertEqual(len(answers), 1)
        self.assertIn("<perception", model.timeline)
        self.assertIn("a person walks (1)", model.timeline)

    def test_close_waits_too(self):
        model, out = SlowDescriber(0.2), []
        g = Graph([VisionNode(model, "Describe.")])
        g.subscribe(VisionResult, out.append)
        g.push(detection(0))
        g.close(10)
        self.assertEqual([v.segment.index for v in out], [0])

    def test_every_segment_is_described_when_skipping_is_off(self):
        model, out = SlowDescriber(0.1), []
        vision = VisionNode(model, "Describe.", skip_if_busy=False)
        g = Graph([vision])
        g.subscribe(VisionResult, out.append)
        for i in range(3):
            g.push(detection(i))
        g.end(10)
        g.close(5)
        self.assertEqual(sorted(v.segment.index for v in out), [0, 1, 2])
        self.assertEqual(vision.skipped, 0)

    def test_a_throttle_replaces_the_rule(self):
        clock = [0.0]
        model, out = SlowDescriber(0.0), []
        g = Graph([VisionNode(model, "Describe.", throttle=MinInterval(10, clock=lambda: clock[0]))])
        g.subscribe(VisionResult, out.append)
        with self.assertLogs("visionloop.vision.node", "WARNING") as logs:
            g.push(detection(0))
            g.push(detection(1))          # within 10 s of #0: skipped
            g.end(5)
            clock[0] = 12.0
            g.push(detection(2))
            g.end(5)
        g.close(5)
        self.assertEqual([v.segment.index for v in out], [0, 2])
        self.assertIn("segment #1 (00:04-00:08): throttled by MinInterval(10s)", logs.output[0])

    def test_a_failed_description_becomes_an_error_and_frees_the_throttle(self):
        model, errors = SlowDescriber(0.05, fail=True), []
        vision = VisionNode(model, "Describe.")
        g = Graph([vision])
        g.subscribe(Error, errors.append)
        g.push(detection(0))
        g.end(5)
        self.assertFalse(vision.throttle.busy)
        g.close(5)
        self.assertEqual([(e.node, e.segment.index, e.message) for e in errors],
                         [("VisionNode", 0, "RuntimeError: model down")])

    def test_cancel_drops_the_description_in_progress(self):
        model, out = SlowDescriber(0.3), []
        g = Graph([VisionNode(model, "Describe.")])
        g.subscribe(VisionResult, out.append)
        g.push(detection(0))
        time.sleep(0.05)
        started = time.monotonic()
        g.cancel(wait=True)
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(out, [])
        self.assertTrue(isinstance(g.nodes[0].throttle, SkipIfBusy))


if __name__ == "__main__":
    unittest.main()
