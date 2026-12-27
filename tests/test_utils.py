"""visionloop.utils: the throttles, and Graph.track (background work that End waits for)."""

import asyncio
import threading
import unittest

from visionloop import End, Error, Graph, MediaSegment, Node, VisionResult
from visionloop.utils import EveryN, MinInterval, SkipIfBusy, Throttle


class ThrottleTest(unittest.TestCase):
    def test_skip_if_busy(self):
        t = SkipIfBusy()
        self.assertTrue(t.acquire("a"))
        self.assertTrue(t.busy)
        self.assertEqual(t.current, "a")
        self.assertFalse(t.acquire("b"))
        self.assertEqual((t.blocked_by, t.skipped), ("a", 1))
        t.release()
        self.assertFalse(t.busy)
        self.assertTrue(t.acquire("c"))

    def test_skip_if_busy_released_on_another_thread(self):
        t = SkipIfBusy()
        self.assertTrue(t.acquire(1))
        threading.Thread(target=t.release).start()
        for _ in range(100):
            if not t.busy:
                break
            threading.Event().wait(0.01)
        self.assertTrue(t.acquire(2))

    def test_only_one_of_many_threads_gets_in(self):
        t, wins = SkipIfBusy(), []
        barrier = threading.Barrier(8)

        def go(i):
            barrier.wait()
            if t.acquire(i):
                wins.append(i)

        threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(len(wins), 1)
        self.assertEqual(t.skipped, 7)

    def test_min_interval(self):
        now = [100.0]
        t = MinInterval(10, clock=lambda: now[0])
        self.assertTrue(t.acquire("a"))
        now[0] = 105.0
        self.assertFalse(t.acquire("b"))
        self.assertEqual(t.blocked_by, "a")
        t.release()                       # no effect: the interval runs from the start
        self.assertFalse(t.acquire("b"))
        now[0] = 110.0
        self.assertTrue(t.acquire("c"))

    def test_base_lets_everything_through(self):
        t = Throttle()
        self.assertTrue(all(t.acquire(i) for i in range(3)))

    def test_every_n(self):
        t = EveryN(5)
        results = [t.acquire(i) for i in range(10)]
        self.assertEqual(results, [True, False, False, False, False, True, False, False, False, False])
        self.assertEqual((t.skipped, t.blocked_by), (8, 5))
        with self.assertRaises(ValueError):
            EveryN(0)


class TrackTest(unittest.TestCase):
    class Background(Node):
        """For each segment, starts a task that waits on `gate`, then publishes a VisionResult."""

        def __init__(self, gate, fail=False):
            self.gate, self.fail = gate, fail

        def setup(self):
            self.subscribe(MediaSegment, self.on)

        def on(self, seg):
            self.track(self.work(seg), seg)

        async def work(self, seg):
            await asyncio.to_thread(self.gate.wait, 5)
            if self.fail:
                raise RuntimeError("late failure")
            self.publish(VisionResult("done %d" % seg.index, seg, None))

    def test_end_waits_for_tracked_tasks_and_what_they_publish(self):
        gate, log = threading.Event(), []
        g = Graph([self.Background(gate)])
        g.subscribe(VisionResult, lambda v: log.append(v.text))
        g.subscribe(End, lambda e: log.append("end"))
        g.push(MediaSegment(0, "batch", 0.0, 4.0))
        threading.Timer(0.2, gate.set).start()
        self.assertTrue(g.end(5))
        g.close(5)
        self.assertEqual(log, ["done 0", "end"])

    def test_a_failing_task_publishes_an_error(self):
        gate, errors = threading.Event(), []
        gate.set()
        g = Graph([self.Background(gate, fail=True)])
        g.subscribe(Error, errors.append)
        g.push(MediaSegment(2, "batch", 0.0, 4.0))
        g.close(5)
        self.assertEqual([(e.node, e.segment.index, e.message) for e in errors],
                         [("Background", 2, "RuntimeError: late failure")])

    def test_track_off_the_graph_thread_raises(self):
        g = Graph([])

        async def nothing():
            pass

        with self.assertRaises(RuntimeError):
            g.track(nothing())
        g.close(5)

    def test_cancel_cancels_tracked_tasks(self):
        gate, log = threading.Event(), []
        g = Graph([self.Background(gate)])
        g.subscribe(VisionResult, lambda v: log.append(v.text))
        g.push(MediaSegment(0, "batch", 0.0, 4.0))
        threading.Event().wait(0.1)
        g.cancel()
        gate.set()
        g._thread.join(5)
        self.assertFalse(g._thread.is_alive())
        self.assertEqual(log, [])


if __name__ == "__main__":
    unittest.main()
