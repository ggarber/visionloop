"""The graph: depth-first dispatch in node order, sync and async handlers, and errors that don't stop it."""

import asyncio
import threading
import unittest

from visionloop import Begin, DetectionResult, End, Error, Graph, MediaSegment, Node, VisionResult


class Fake(Node):
    """Subscribes to `src`; for each item logs (name, index) and publishes `make(item)`, or raises."""

    def __init__(self, name, log, src, make=None, fail=False):
        self.name, self.log, self.src, self.make, self.fail = name, log, src, make, fail

    def setup(self):
        self.subscribe(self.src, self.on)

    def on(self, item):
        seg = item if isinstance(item, MediaSegment) else item.segment
        self.log.append((self.name, seg.index if seg else None))
        if self.fail:
            raise RuntimeError("boom")
        if self.make:
            self.publish(self.make(item))


def detection(seg, detected=True):
    return DetectionResult(
        detected, 0.9 if detected else 0.1, {"person": 0.9 if detected else 0.1}, ["person"], {}, 4.0, segment=seg
    )


class GraphTest(unittest.TestCase):
    def test_depth_first_in_node_order(self):
        log = []
        g = Graph(
            [
                Fake("detect", log, MediaSegment, detection),
                Fake("observe", log, DetectionResult),
                Fake("vision", log, DetectionResult, lambda d: VisionResult("text", d.segment, d)),
                Fake("llm", log, VisionResult),
            ]
        )
        for i in range(2):
            g.push(MediaSegment(i, "batch", i * 4.0, i * 4.0 + 4))
        g.close(5)
        self.assertEqual(
            log,
            [
                ("detect", 0),
                ("observe", 0),
                ("vision", 0),
                ("llm", 0),
                ("detect", 1),
                ("observe", 1),
                ("vision", 1),
                ("llm", 1),
            ],
        )

    def test_failure_becomes_error_with_segment(self):
        log, errors = [], []
        g = Graph([Fake("detect", log, MediaSegment, fail=True), Fake("after", log, MediaSegment)])
        g.subscribe(Error, errors.append)
        g.push(MediaSegment(3, "realtime", 0.0, 4.0))
        g.close(5)
        self.assertEqual(log, [("detect", 3), ("after", 3)])  # later subscribers still get the item
        self.assertEqual([(e.node, e.segment.index, e.message) for e in errors], [("detect", 3, "RuntimeError: boom")])

    def test_async_handlers_awaited_in_order(self):
        log = []

        async def slow(seg):
            await asyncio.sleep(0.02)
            log.append(("slow", seg.index))

        g = Graph([])
        g.subscribe(MediaSegment, slow)
        g.subscribe(MediaSegment, lambda s: log.append(("sync", s.index)))
        for i in range(3):
            g.push(MediaSegment(i, "batch", 0.0, 4.0))
        g.close(5)
        # each async handler finishes before the next subscriber, and items never overlap
        self.assertEqual(log, [("slow", 0), ("sync", 0), ("slow", 1), ("sync", 1), ("slow", 2), ("sync", 2)])

    def test_awaited_publish_dispatches_right_away(self):
        log = []

        class Async(Node):
            def setup(self):
                self.subscribe(MediaSegment, self.on)

            async def on(self, seg):
                log.append("before")
                await self.publish(detection(seg))
                log.append("after")
                await self.publish(VisionResult("x", seg))
                log.append("end")

        g = Graph([Async()])
        g.subscribe(DetectionResult, lambda d: log.append("detection"))
        g.subscribe(VisionResult, lambda v: log.append("vision"))
        g.subscribe(MediaSegment, lambda s: log.append("next subscriber"))
        g.push(MediaSegment(0, "batch", 0.0, 4.0))
        g.close(5)
        self.assertEqual(log, ["before", "detection", "after", "vision", "end", "next subscriber"])

    def test_unawaited_publish_runs_after_the_handler_before_the_next_subscriber(self):
        log = []

        class Sync(Node):
            def setup(self):
                self.subscribe(MediaSegment, self.on)

            def on(self, seg):
                self.publish(detection(seg))
                self.publish(VisionResult("x", seg))
                log.append("handler done")

        class Mixed(Node):
            def setup(self):
                self.subscribe(MediaSegment, self.on)

            async def on(self, seg):
                self.publish(DetectionResult(False, 0.1, {}, [], {}, 1.0, segment=seg))  # not awaited
                await self.publish(VisionResult("awaited", seg))  # flushes the one above first
                log.append("mixed done")

        g = Graph([Sync(), Mixed()])
        g.subscribe(DetectionResult, lambda d: log.append("detection %s" % d.detected))
        g.subscribe(VisionResult, lambda v: log.append("vision %s" % v.text))
        g.subscribe(MediaSegment, lambda s: log.append("last subscriber"))
        g.push(MediaSegment(0, "batch", 0.0, 4.0))
        g.close(5)
        self.assertEqual(
            log,
            [
                "handler done",
                "detection True",
                "vision x",
                "detection False",
                "vision awaited",
                "mixed done",
                "last subscriber",
            ],
        )

    def test_async_failure_becomes_error_after_what_it_published(self):
        log, errors = [], []

        class Failing(Node):
            def setup(self):
                self.subscribe(MediaSegment, self.on)

            async def on(self, seg):
                await asyncio.sleep(0)
                self.publish(detection(seg))
                raise ValueError("bad video")

        g = Graph([Failing()])
        g.subscribe(DetectionResult, lambda d: log.append("detection"))
        g.subscribe(Error, lambda e: log.append("error"))
        g.subscribe(Error, errors.append)
        g.subscribe(MediaSegment, lambda s: log.append("after"))
        g.push(MediaSegment(5, "batch", 0.0, 4.0))
        g.close(5)
        self.assertEqual(log, ["detection", "error", "after"])
        self.assertEqual(
            [(e.node, e.segment.index, e.message) for e in errors], [("Failing", 5, "ValueError: bad video")]
        )

    def test_publish_from_another_thread_is_queued(self):
        log = []
        g = Graph([])
        g.subscribe(MediaSegment, lambda s: log.append((s.index, threading.current_thread() is g._thread)))
        t = threading.Thread(target=lambda: g.publish(MediaSegment(7, "batch", 0.0, 1.0)))
        t.start()
        t.join()
        g.close(5)
        self.assertEqual(log, [(7, True)])

    def test_cancel_drops_queued_items(self):
        log, started = [], threading.Event()
        release = threading.Event()

        async def slow(seg):
            started.set()
            await asyncio.to_thread(release.wait, 5)
            log.append(seg.index)

        g = Graph([])
        g.subscribe(MediaSegment, slow)
        for i in range(3):
            g.push(MediaSegment(i, "batch", 0.0, 1.0))
        started.wait(5)
        g.cancel()
        release.set()
        g._thread.join(5)
        self.assertEqual(log, [0])
        self.assertFalse(g._thread.is_alive())


class EventTest(unittest.TestCase):
    """Every item is an Event; `source` says who published it."""

    def test_source_is_set_by_publish_and_push(self):
        seen = []

        class Detector(Node):
            def setup(self):
                self.subscribe(MediaSegment, lambda s: self.publish(detection(s)))

        detector = Detector()
        g = Graph([detector])
        g.subscribe(MediaSegment, seen.append)
        g.subscribe(DetectionResult, seen.append)
        g.subscribe(Begin, seen.append)
        pusher = object()
        mine = MediaSegment(1, "batch", 0.0, 1.0, source="kept")
        g.push(MediaSegment(0, "batch", 0.0, 1.0), source=pusher)
        g.push(mine, source=pusher)  # already set: kept
        g.push(MediaSegment(2, "batch", 0.0, 1.0))
        g.close(5)
        begin, d0, s0, d1, s1, d2, s2 = seen  # the detector (added first) handles each segment first
        self.assertIs(begin.source, g)  # what the graph publishes itself
        self.assertIs(s0.source, pusher)
        self.assertIs(d0.source, detector)  # Node.publish passes the node
        self.assertEqual(s1.source, "kept")
        self.assertIsNone(s2.source)  # pushed by the app without saying
        self.assertNotIn("source", repr(s0))

    def test_only_events(self):
        g = Graph([])
        with self.assertRaisesRegex(TypeError, "isn't an Event"):
            g.push({"not": "an event"})
        g.close(5)

    def test_a_node_never_receives_its_own_events(self):
        got = []

        class Echo(Node):
            """Republishes every DetectionResult it gets: without the rule this would loop forever."""

            def setup(self):
                self.subscribe(DetectionResult, self.on)

            def on(self, d):
                got.append(d)
                self.publish(DetectionResult(d.detected, d.probability, {}, [], {}, 1.0))

        echo = Echo()
        others = []
        g = Graph([echo])
        g.subscribe(DetectionResult, others.append)
        g.push(detection(MediaSegment(0, "batch", 0.0, 1.0)))
        g.close(5)
        self.assertEqual(len(got), 1)  # only the pushed one, not its own
        self.assertEqual(len(others), 2)  # other subscribers get both


class LifecycleTest(unittest.TestCase):
    """Begin -> items -> End -> close()."""

    class Recorder(Node):
        def __init__(self, name, log):
            self.name, self.log = name, log

        def setup(self):
            for t in (Begin, MediaSegment, End):
                self.subscribe(t, lambda item, t=t: self.log.append((self.name, t.__name__)))

        def close(self):
            self.log.append((self.name, "close"))

    def test_begin_first_end_last_then_close_in_reverse_order(self):
        log = []
        g = Graph([self.Recorder("a", log), self.Recorder("b", log)], name="g")
        g.push(MediaSegment(0, "batch", 0.0, 1.0))
        g.close(5)
        g.close(5)  # twice: nothing more happens
        self.assertEqual(
            log,
            [
                ("a", "Begin"),
                ("b", "Begin"),
                ("a", "MediaSegment"),
                ("b", "MediaSegment"),
                ("a", "End"),
                ("b", "End"),
                ("b", "close"),
                ("a", "close"),
            ],
        )
        self.assertEqual(g.begin.graph, "g")

    def test_end_keeps_the_graph_running_until_close(self):
        log = []
        g = Graph([self.Recorder("a", log)])
        self.assertTrue(g.end(5))
        self.assertTrue(g.end(5))  # End only once
        g.push(MediaSegment(1, "batch", 0.0, 1.0))  # still handled after end()
        g.close(5)
        self.assertEqual(log, [("a", "Begin"), ("a", "End"), ("a", "MediaSegment"), ("a", "close")])

    def test_only_the_graph_publishes_begin_and_end(self):
        errors = []

        class Faker(Node):
            def setup(self):
                self.subscribe(MediaSegment, lambda s: self.publish(End()))

        g = Graph([Faker()])
        g.subscribe(Error, errors.append)
        with self.assertRaises(TypeError):
            g.push(End())
        with self.assertRaises(TypeError):
            g.push(Begin())
        g.push(MediaSegment(0, "batch", 0.0, 1.0))
        g.close(5)
        self.assertEqual([type(e.exception) for e in errors], [TypeError])

    def test_a_failing_close_does_not_stop_the_others(self):
        log = []

        class Broken(Node):
            def close(self):
                raise RuntimeError("boom")

        g = Graph([self.Recorder("a", log), Broken()])
        released = []
        g.on_close(lambda: released.append(True))
        with self.assertLogs("visionloop.graph", level="ERROR"):
            g.close(5)
        self.assertIn(("a", "close"), log)
        self.assertEqual(released, [True])

    def test_cancel_releases_without_end(self):
        log = []
        g = Graph([self.Recorder("a", log)])
        g.cancel(wait=True)
        self.assertNotIn(("a", "End"), log)
        self.assertEqual(log[-1], ("a", "close"))

    def test_context_manager_closes_and_cancels_on_error(self):
        log = []
        with Graph([self.Recorder("a", log)]):
            pass
        self.assertIn(("a", "End"), log)
        self.assertEqual(log[-1], ("a", "close"))

        err_log = []
        with self.assertRaises(RuntimeError), Graph([self.Recorder("b", err_log)]):
            raise RuntimeError("boom")
        self.assertNotIn(("b", "End"), err_log)
        self.assertEqual(err_log[-1], ("b", "close"))


if __name__ == "__main__":
    unittest.main()
