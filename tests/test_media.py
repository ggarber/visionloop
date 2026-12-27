"""Video input: time windows, a fragmented MP4 cut into segments while it arrives, and
MediaSegment.decode() (needs ffmpeg)."""

import asyncio
import os
import shutil
import subprocess
import tempfile
import unittest

from visionloop import DetectionResult, Error, Graph, MediaSegment, Node
from visionloop.detection import DetectionNode, Detector, Query
from visionloop.media import DecodeError, StreamSource
from visionloop.media.segmenter import time_windows

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class CountFrames(Detector):
    """No model: 'detects' when the clip has frames."""

    def detect(self, clip, query):
        n = len(clip.frames)
        return DetectionResult(
            n > 0, 1.0 if n else 0.0, {"frames": 1.0 if n else 0.0}, list(query.targets), {"n": n}, clip.duration_s
        )


def detection_node(**opts):
    return DetectionNode(Query(criteria={}, targets=["frames"]), CountFrames(), **opts)


class TimeWindowsTest(unittest.TestCase):
    def test_batch_then_realtime_and_short_tail_merged(self):
        windows = time_windows(25.5, buffered_s=12.0, lengths={"batch": 10.0, "realtime": 4.0})
        self.assertEqual(
            [(w.mode, w.start_s, w.end_s) for w in windows],
            [
                ("batch", 0.0, 10.0),
                ("batch", 10.0, 12.0),
                ("realtime", 12.0, 16.0),
                ("realtime", 16.0, 20.0),
                ("realtime", 20.0, 24.0),
                ("realtime", 24.0, 25.5),
            ],
        )

    def test_overlapping_time_windows(self):
        windows = time_windows(8.0, buffered_s=0.0, lengths={"batch": 4.0, "realtime": 4.0}, overlap_s=2.0)
        self.assertEqual(
            [(w.mode, w.start_s, w.end_s) for w in windows], [("realtime", 0.0, 4.0), ("realtime", 2.0, 8.0)]
        )


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class StreamSourceTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "test.mp4")
        # 12 s of test pattern, a keyframe and a fragment every second
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=10:duration=12",
                "-c:v",
                "libx264",
                "-g",
                "10",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "frag_keyframe+empty_moov+default_base_moof",
                self.path,
            ],
            check=True,
        )

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_fmp4_cut_while_arriving_and_decoded(self):
        segments, detections = [], []
        graph = Graph([detection_node(fps=1.0)])
        graph.subscribe(MediaSegment, segments.append)
        graph.subscribe(DetectionResult, detections.append)
        source = StreamSource(graph, buffered_s=8.0, batch_s=4.0, realtime_s=2.0, workdir=self.dir)
        with open(self.path, "rb") as f:
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                source.feed(chunk)
        source.end(self.path)
        graph.end(30)
        files = [s.path for s in segments]
        self.assertTrue(all(os.path.exists(p) for p in files))  # decoding leaves the files...
        graph.close()
        self.assertFalse(any(os.path.exists(p) for p in files))  # ...until the graph is closed
        self.assertFalse(os.path.exists(source.dir))
        self.assertTrue(source.fragmented)
        self.assertEqual(
            [(s.mode, s.start_s) for s in segments],
            [("batch", 0.0), ("batch", 4.0), ("realtime", 8.0), ("realtime", 10.0)],
        )
        self.assertEqual(len(segments), 4)
        self.assertTrue(all(s.frames for s in segments))
        # the DetectionResult carries the decoded MediaSegment
        self.assertEqual([d.segment for d in detections], segments)
        self.assertTrue(all({"queued_s", "decode_s", "detect_s"} <= set(s.timings) for s in segments))

    def test_decode_cached_shared_and_file_kept(self):
        seg = MediaSegment(0, "batch", 0.0, None, path=self.path, closed_at=0.0)
        calls = []
        real = MediaSegment._decode

        async def counted(self_, key):
            calls.append(key)
            return await real(self_, key)

        async def run():
            a, b = await asyncio.gather(seg.decode(fps=1.0), seg.decode(fps=1.0))  # at the same time: one decode
            c = await seg.decode(fps=1.0)  # later: cached
            d = await seg.decode(fps=0.5)  # other options: another decode
            return a, b, c, d

        MediaSegment._decode = counted
        try:
            a, b, c, d = asyncio.run(run())
        finally:
            MediaSegment._decode = real
        self.assertIs(a, b)
        self.assertIs(a, c)
        self.assertIsNot(a, d)
        self.assertEqual(calls, [(1.0, 32, 512), (0.5, 32, 512)])
        self.assertIs(a, seg)
        self.assertEqual(len(a.frames), 12)
        self.assertEqual(seg.end_s, 12.0)  # filled in from the decoded duration
        self.assertIn("decode_s", seg.timings)
        self.assertIn("queued_s", seg.timings)
        self.assertTrue(os.path.exists(self.path))  # decoding doesn't delete the file

    def test_decode_cut_segment(self):
        seg = MediaSegment(1, "batch", 4.0, 8.0, path=self.path, cut=True)
        clip = asyncio.run(seg.decode(fps=1.0, max_px=64))
        self.assertEqual(len(clip.frames), 4)
        self.assertLessEqual(max(clip.frames[0].size), 64)

    def test_decode_failure_raised_to_every_caller_and_an_error_in_a_graph(self):
        bad = os.path.join(self.dir, "bad.mp4")
        with open(bad, "wb") as f:
            f.write(b"not a video")
        seg = MediaSegment(2, "batch", 0.0, 4.0, path=bad)

        async def twice():
            out = []
            for _ in range(2):
                try:
                    await seg.decode()
                except DecodeError as e:
                    out.append(e)
            return out

        errors = asyncio.run(twice())
        self.assertEqual(len(errors), 2)
        self.assertIs(errors[0], errors[1])  # decoded once: the same failure

        graph_errors = []
        graph = Graph([detection_node()])
        graph.subscribe(Error, graph_errors.append)
        graph.push(MediaSegment(3, "batch", 0.0, 4.0, path=bad))
        graph.close(30)
        self.assertEqual(
            [(e.node, e.segment.index, isinstance(e.exception, ValueError)) for e in graph_errors],
            [("DetectionNode", 3, True)],
        )

    def test_results_point_at_the_decoded_segment(self):
        from visionloop import VisionResult
        from visionloop.models import Model
        from visionloop.vision import VisionNode

        class FakeModel(Model):
            def generate(self, messages, **kw):
                return "a test pattern", {"prompt": 1, "new": 1, "s": 0.0}

        detections, visions = [], []
        graph = Graph([detection_node(fps=1.0), VisionNode(FakeModel(), "Describe.")])
        graph.subscribe(DetectionResult, detections.append)
        graph.subscribe(VisionResult, visions.append)
        seg = MediaSegment(0, "batch", 0.0, 12.0, path=self.path)
        graph.push(seg)
        graph.close(30)
        (d,), (v,) = detections, visions
        self.assertIs(d.segment, seg)  # CountFrames left it out: the node set it
        self.assertIs(v.segment, seg)
        self.assertIs(v.detection, d)

    def test_nodes_share_one_decode(self):
        seen = []

        class Watcher(Node):
            def setup(self):
                self.subscribe(DetectionResult, self.on)

            async def on(self, d):
                seen.append((d.segment, await d.segment.decode(fps=1.0)))

        graph = Graph([detection_node(fps=1.0), Watcher()])
        graph.push(MediaSegment(0, "batch", 0.0, 12.0, path=self.path))
        graph.close(30)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0][0], seen[0][1])

    def test_fmp4_overlapping_windows_2s_fragments(self):
        segments = []
        graph = Graph([detection_node(fps=1.0)])
        graph.subscribe(MediaSegment, segments.append)
        source = StreamSource(graph, buffered_s=0.0, batch_s=4.0, realtime_s=4.0, overlap_s=2.0, workdir=self.dir)
        # 8 s of 2s fragments -> window 0: 0-4s (4s), window 1: 2-8s (6s)
        path_8s = os.path.join(self.dir, "test8.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=10:duration=8",
                "-c:v",
                "libx264",
                "-g",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "frag_keyframe+empty_moov+default_base_moof",
                path_8s,
            ],
            check=True,
        )
        with open(path_8s, "rb") as f:
            while chunk := f.read(4096):
                source.feed(chunk)
        source.end(path_8s)
        graph.end(30)
        self.assertEqual([(s.start_s, s.end_s, s.trim_s) for s in segments], [(0.0, 4.0, 0.0), (2.0, 8.0, 0.0)])
        self.assertEqual([len(s.frames) for s in segments], [4, 6])
        graph.close()

    def test_fmp4_overlapping_windows_4s_fragments(self):
        segments = []
        graph = Graph([detection_node(fps=1.0)])
        graph.subscribe(MediaSegment, segments.append)
        source = StreamSource(graph, buffered_s=0.0, batch_s=4.0, realtime_s=4.0, overlap_s=2.0, workdir=self.dir)
        # Two 4s fragments -> window 0: 0-4s (4s), window 1: 2-8s (6s with 2s trimmed from frag 0)
        path_4s = os.path.join(self.dir, "test4s.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=10:duration=8",
                "-c:v",
                "libx264",
                "-g",
                "40",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "frag_keyframe+empty_moov+default_base_moof",
                path_4s,
            ],
            check=True,
        )
        with open(path_4s, "rb") as f:
            while chunk := f.read(4096):
                source.feed(chunk)
        source.end(path_4s)
        graph.end(30)
        self.assertEqual([(s.start_s, s.end_s, s.trim_s) for s in segments], [(0.0, 4.0, 0.0), (2.0, 8.0, 2.0)])
        self.assertEqual([len(s.frames) for s in segments], [4, 6])
        graph.close()


if __name__ == "__main__":
    unittest.main()
