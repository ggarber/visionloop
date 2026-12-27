"""Context: tagged lines per window (detection, perception, ...), and compaction into a running summary."""

import time
import unittest

from visionloop import MediaSegment
from visionloop.agent import Context


def seg(i, length=10.0):
    return MediaSegment(i, "batch", i * length, (i + 1) * length)


class ContextTest(unittest.TestCase):
    def test_line_is_replaced_and_kept_on_one_line(self):
        c = Context()
        c.add(seg(0), "nothing detected")
        c.add(seg(0), "person (p=0.90):\n  A man\nwaves.")
        self.assertEqual(
            c.lines(),
            ['<observation start="00:00" end="00:10" mode="batch">person (p=0.90): A man waves.' "</observation>"],
        )

    def test_detection_and_perception_are_separate_tagged_lines(self):
        c = Context()
        c.add(seg(0), "person (p=0.90)", "detection")
        c.add(seg(1), "nothing detected (p=0.10)", "detection")
        text = c.add(seg(0), "A man waves.", "perception")  # added beside the detection, not replacing it
        self.assertEqual(
            text.split("\n"),
            [
                '<detection start="00:00" end="00:10" mode="batch">person (p=0.90)</detection>',
                '<perception start="00:00" end="00:10" mode="batch">A man waves.</perception>',
            ],
        )
        self.assertEqual(
            c.lines(),
            [
                '<detection start="00:00" end="00:10" mode="batch">person (p=0.90)</detection>',
                '<perception start="00:00" end="00:10" mode="batch">A man waves.</perception>',
                '<detection start="00:10" end="00:20" mode="batch">nothing detected (p=0.10)</detection>',
            ],
        )

    def test_model_text_cannot_break_the_tags(self):
        c = Context()
        c.add(seg(0), "a <b>bold</perception> claim & more", "perception")
        self.assertEqual(
            c.lines(),
            [
                '<perception start="00:00" end="00:10" mode="batch">'
                "a &lt;b&gt;bold&lt;/perception&gt; claim &amp; more</perception>"
            ],
        )
        with self.assertRaises(ValueError):
            c.add(seg(0), "x", "thought")

    def test_compaction_keeps_the_newest_lines(self):
        calls = []

        def summarize(previous, lines):
            calls.append((previous, lines))
            return "summary %d" % len(calls)

        c = Context(summarize, compact_at=4, keep_recent=2)
        for i in range(6):
            c.add(seg(i), "line %d" % i)
        # 4 lines -> the oldest 2 folded; 4 again at i=5 -> 2 more folded together with the summary
        self.assertEqual([len(lines) for _, lines in calls], [2, 2])
        self.assertEqual(calls[1][0], "summary 1")
        self.assertEqual(
            c.lines(),
            [
                '<summary start="00:00" end="00:40">summary 2</summary>',
                '<observation start="00:40" end="00:50" mode="batch">line 4</observation>',
                '<observation start="00:50" end="01:00" mode="batch">line 5</observation>',
            ],
        )

    def test_history_keeps_compacted_lines_and_marks_compactions(self):
        c = Context(lambda previous, lines: "summary", compact_at=3, keep_recent=1)
        c.add(seg(0), "first")
        c.add(seg(0), "first, described")  # replaced: only the latest version is kept
        for i in range(1, 4):
            c.add(seg(i), "line %d" % i)
        h = c.history()
        self.assertEqual([e["type"] for e in h], ["line", "line", "line", "compaction", "line"])
        self.assertEqual(
            h[0]["text"], '<observation start="00:00" end="00:10" mode="batch">first, described</observation>'
        )
        self.assertEqual(
            (h[3]["windows"], h[3]["summary"], h[3]["start_s"], h[3]["end_s"]), ([0, 1], "summary", 0.0, 20.0)
        )
        self.assertEqual(
            h[4],
            {
                "type": "line",
                "window": 3,
                "start_s": 30.0,
                "end_s": 40.0,
                "text": '<observation start="00:30" end="00:40" mode="batch">line 3</observation>',
            },
        )
        self.assertEqual(len(c.lines()), 3)  # the context itself is compacted
        h[0]["text"] = "changed"
        self.assertIn("first, described", c.history()[0]["text"])  # copies

    def test_failed_compaction_loses_nothing(self):
        def summarize(previous, lines):
            raise RuntimeError("model down")

        c = Context(summarize, compact_at=2, keep_recent=1)
        for i in range(3):
            c.add(seg(i), "line %d" % i)
        self.assertEqual(len(c.lines()), 3)
        self.assertEqual(c.compactions[0]["error"], "RuntimeError: model down")
        failed = [e for e in c.history() if e["type"] == "compaction"]
        self.assertEqual((failed[0]["summary"], failed[0]["error"]), (None, "RuntimeError: model down"))

    def test_plain_text_strips_xml_tags(self):
        c = Context()
        c.add(seg(0), "person (p=0.90)", "detection")
        c.add(seg(0), "A <bold> & clear view.", "perception")
        self.assertEqual(c.plain_text(), "person (p=0.90)\nA <bold> & clear view.")

    def test_background_compact_does_not_block_add(self):
        import threading

        gate = threading.Event()

        def slow_summarize(previous, lines):
            gate.wait(2.0)
            return "bg summary"

        c = Context(slow_summarize, compact_at=2, keep_recent=1, background_compact=True)
        t0 = time.monotonic()
        c.add(seg(0), "line 0")
        c.add(seg(1), "line 1")
        self.assertLess(time.monotonic() - t0, 0.2)
        gate.set()
        for _ in range(50):
            if c.summary == "bg summary":
                break
            time.sleep(0.01)
        self.assertEqual(c.summary, "bg summary")


if __name__ == "__main__":
    unittest.main()
