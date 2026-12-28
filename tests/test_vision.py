"""The VisionNode describes in the background: a segment detected while a description is in progress
is skipped (with a warning), and End waits for the description so the AgentNode sees it. Fake slow
models, no GPU."""

import threading
import time
import unittest

from PIL import Image

from visionloop import AgentResult, DetectionResult, End, Error, Graph, MediaSegment, Node, VisionResult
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
    seg = MediaSegment(
        i,
        "realtime",
        i * seconds,
        (i + 1) * seconds,
        frames=[Image.new("RGB", (32, 32))] * 4,
        times=[0.0, 1.0, 2.0, 3.0],
        duration_s=seconds,
        fps=1.0,
    )
    return DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, seconds, segment=seg)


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
            g.push(detection(1))  # arrives while #0 is being described: skipped
            g.end(10)
        g.close(5)
        # the graph didn't wait for the description: #1's detection was handled before #0's result
        self.assertEqual(log, [("detection", 0), ("detection", 1), ("vision", 0), ("end", None)])
        self.assertEqual(len(model.described), 1)
        self.assertEqual(vision.skipped, 1)
        self.assertEqual(
            logs.output,
            [
                "WARNING:visionloop.vision.node:VisionNode skipped segment #1 (00:04-00:08): "
                "still describing segment #0 (00:00-00:04)"
            ],
        )
        self.assertNotIn(threading.main_thread().name, model.threads)  # describe ran on a worker thread

    def test_end_waits_for_the_description_so_the_agent_sees_it(self):
        model, answers = SlowDescriber(0.3), []
        agent = AgentNode(model, "Watch.")
        g = Graph([agent, VisionNode(model, "Describe.")])
        g.subscribe(AgentResult, answers.append)
        g.push(detection(0))
        g.end(10)  # End is queued right after: it must wait for the description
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
            g.push(detection(1))  # within 10 s of #0: skipped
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
        self.assertEqual(
            [(e.node, e.segment.index, e.message) for e in errors], [("VisionNode", 0, "RuntimeError: model down")]
        )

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


class FrameCounter(Model):
    """describe() records how many frames it got and the prompt."""

    def __init__(self):
        self.calls = []

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        self.calls.append((len(frames), round(fps, 2), prompt))
        return "described", {"s": 0.0}


def window(i, detected=True, seconds=4.0, start=None, frames=4):
    start = i * seconds if start is None else start
    times = [k * seconds / frames for k in range(frames)]
    seg = MediaSegment(
        i,
        "realtime",
        start,
        start + seconds,
        frames=[Image.new("RGB", (32, 32), (i, 0, 0))] * frames,
        times=times,
        duration_s=seconds,
        fps=frames / seconds,
    )
    return DetectionResult(detected, 0.9 if detected else 0.1, {"person": 0.9}, ["person"], {}, seconds, segment=seg)


class VisionNodeOverlapTest(unittest.TestCase):
    def run_windows(self, node, windows):
        g = Graph([node])
        for w in windows:
            g.push(w)
            g.end(5) if w is windows[-1] else time.sleep(0.05)
        g.close(5)

    def test_without_overlap_each_window_alone(self):
        model = FrameCounter()
        self.run_windows(VisionNode(model, "Describe.", skip_if_busy=False), [window(0), window(1)])
        self.assertEqual([c[0] for c in model.calls], [4, 4])
        self.assertIn("This clip is 00:04-00:08", model.calls[1][2])

    def test_overlap_adds_the_previous_windows_last_seconds(self):
        model = FrameCounter()
        node = VisionNode(model, "Describe.", skip_if_busy=False, overlap_s=2.0)
        w0, w1 = window(0), window(1)
        self.run_windows(node, [w0, w1])
        # the first window has nothing before it; the second gets #0's frames at 2 s and 3 s
        self.assertEqual([c[0] for c in model.calls], [4, 6])
        self.assertIn("This clip is 00:00-00:04", model.calls[0][2])
        self.assertIn("This clip is 00:02-00:08", model.calls[1][2])
        self.assertEqual(model.calls[1][1], 1.0)  # 6 frames over 6 s
        self.assertEqual(w1.segment.timings["vision_overlap_s"], 2.0)
        self.assertNotIn("vision_overlap_s", w0.segment.timings)

    def test_overlap_uses_a_window_that_was_not_detected(self):
        model = FrameCounter()
        node = VisionNode(model, "Describe.", skip_if_busy=False, overlap_s=4.0)
        self.run_windows(node, [window(0, detected=False), window(1)])
        self.assertEqual([c[0] for c in model.calls], [8])  # #0 isn't described, but #1 sees it
        self.assertIn("This clip is 00:00-00:08", model.calls[0][2])

    def test_no_overlap_across_a_gap(self):
        model = FrameCounter()
        node = VisionNode(model, "Describe.", skip_if_busy=False, overlap_s=2.0)
        self.run_windows(node, [window(0), window(1, start=10.0)])
        self.assertEqual([c[0] for c in model.calls], [4, 4])

    def test_overlap_respects_max_frames(self):
        model = FrameCounter()
        node = VisionNode(model, "Describe.", skip_if_busy=False, overlap_s=4.0, max_frames=6)
        self.run_windows(node, [window(0, frames=8), window(1, frames=8)])
        self.assertEqual([c[0] for c in model.calls], [6, 6])

    def test_overlap_spans_multiple_short_segments(self):
        model = FrameCounter()
        node = VisionNode(model, "Describe.", skip_if_busy=False, overlap_s=2.0)
        segs = [
            window(0, detected=False, seconds=1.0, frames=2),
            window(1, detected=False, seconds=1.0, frames=2),
            window(2, detected=True, seconds=1.0, frames=2),
        ]
        self.run_windows(node, segs)
        # #2 (2-3s) gets 2s of overlap from #0 and #1 (4 frames) + its own 2 frames = 6 frames
        self.assertEqual([c[0] for c in model.calls], [6])
        self.assertIn("This clip is 00:00-00:03", model.calls[0][2])

    def test_window_s_groups_short_segments_with_overlap(self):
        model = FrameCounter()
        node = VisionNode(model, "Describe.", skip_if_busy=False, window_s=3.0, overlap_s=2.0)
        segs = [
            window(0, detected=False, seconds=1.0, frames=2),
            window(1, detected=False, seconds=1.0, frames=2),
            window(2, detected=True, seconds=1.0, frames=2),
            window(3, detected=False, seconds=1.0, frames=2),
            window(4, detected=True, seconds=1.0, frames=2),
            window(5, detected=True, seconds=1.0, frames=2),
            window(6, detected=False, seconds=1.0, frames=2),
        ]
        self.run_windows(node, segs)
        # Group 1: #2,#3,#4 (2-5s) with 2s overlap (#0,#1 -> 4 frames) => 10 frames, 00:00-00:05
        # Group 2: #5,#6 (5-7s) flushed on End with 2s overlap (#3,#4 -> 4 frames) => 8 frames, 00:03-00:07
        self.assertEqual([c[0] for c in model.calls], [10, 8])
        self.assertIn("This clip is 00:00-00:05", model.calls[0][2])
        self.assertIn("Detected in a 3.0s clip: person (p=0.90).", model.calls[0][2])
        self.assertIn("This clip is 00:03-00:07", model.calls[1][2])

    def test_window_s_flushes_on_gap(self):
        model = FrameCounter()
        node = VisionNode(model, "Describe.", skip_if_busy=False, window_s=4.0, overlap_s=1.0)
        segs = [
            window(0, detected=True, seconds=1.0, start=0.0, frames=2),
            window(1, detected=True, seconds=1.0, start=10.0, frames=2),
        ]
        self.run_windows(node, segs)
        self.assertEqual([c[0] for c in model.calls], [2, 2])
        self.assertIn("This clip is 00:00-00:01", model.calls[0][2])
        self.assertIn("This clip is 00:10-00:11", model.calls[1][2])

    def test_window_s_flushes_before_end_subscribers(self):
        from visionloop import AgentResult, Graph
        from visionloop.agent import AgentNode
        from visionloop.models.base import Model

        class EchoModel(Model):
            def describe(self, frames, fps, system, prompt, max_new_tokens=200):
                return "saw person", {"s": 0.0}

            def chat(self, messages, tools=None, **kwargs):
                return "summary: " + messages[-1]["content"], [], {"s": 0.0}

        model = EchoModel()
        agent = AgentNode(model, "Summarize.", require_detection=False)
        vision = VisionNode(model, "Describe.", window_s=4.0)
        g = Graph([agent, vision])
        results = []
        g.subscribe(AgentResult, results.append)
        g.push(window(0, detected=True, seconds=1.0, frames=2))
        g.push(window(1, detected=True, seconds=1.0, frames=2))
        g.close(5)
        self.assertEqual(len(results), 1)
        self.assertIn("saw person", results[0].text)
