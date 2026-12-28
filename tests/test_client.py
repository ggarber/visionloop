"""MediaSource (on a file), RingBuffer, DetectionNode (object names) and the default Client, against an
in-memory server. No camera or model needed; the video tests need ffmpeg."""

import os
import shutil
import subprocess
import tempfile
import threading
import unittest

from visionloop import BATCH, REALTIME, AgentResult, DetectionResult, End, Graph, MediaSegment, ReleasedSegment
from visionloop.client import Client
from visionloop.detection import DetectionNode, Detector
from visionloop.media import MediaSource, RingBuffer, camera_input
from visionloop.transport import TransportNode, codec, memory_pair

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def make_video(path, seconds=9):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=10:duration=%d" % seconds,
            "-pix_fmt",
            "yuv420p",
            path,
        ],
        check=True,
    )


class IndexDetector(Detector):
    """Detects the target in the segments whose index is in `hits`."""

    def __init__(self, hits):
        self.hits = set(hits)

    def detect(self, seg, query):
        p = 0.9 if seg.index in self.hits else 0.1
        return DetectionResult(
            p >= query.threshold, p, {query.targets[0]: p, "nothing": 1 - p}, list(query.targets), {}, seg.duration_s
        )


def collect(graph, data_type):
    items = []
    graph.subscribe(data_type, items.append)
    return items


class CameraInputTest(unittest.TestCase):
    def test_platform_inputs(self):
        self.assertEqual(camera_input(None, "darwin")[-2:], ["-i", "0:none"])
        self.assertEqual(camera_input(2, "linux")[-1], "/dev/video2")
        self.assertEqual(camera_input("/dev/video5", "linux")[-1], "/dev/video5")
        with self.assertRaises(ValueError):
            camera_input(None, "win32")


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class MediaSourceTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.video = os.path.join(self.dir, "in.mp4")
        make_video(self.video)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_default_chunk_s_is_one_second(self):
        camera = MediaSource(source=self.video, realtime=False, workdir=self.dir)
        self.assertEqual(camera.chunk_s, 1.0)
        graph = Graph([camera])
        segments = collect(graph, MediaSegment)
        camera.start()
        self.assertTrue(camera.wait(30))
        graph.close()
        self.assertEqual(len(segments), 9)

    def test_file_in_chunks(self):
        camera = MediaSource(source=self.video, chunk_s=2, realtime=False, workdir=self.dir)
        graph = Graph([camera])
        segments = collect(graph, MediaSegment)
        with self.assertRaises(RuntimeError):
            MediaSource().start()  # not in a graph
        camera.start()
        self.assertTrue(camera.wait(30))
        graph.end()
        self.assertEqual(len(segments), 5)  # 2+2+2+2+1 s
        self.assertEqual([s.index for s in segments], [0, 1, 2, 3, 4])
        self.assertEqual({s.mode for s in segments}, {REALTIME})
        self.assertAlmostEqual(segments[0].start_s, 0.0, places=1)
        self.assertAlmostEqual(segments[1].start_s, 2.0, places=1)
        self.assertAlmostEqual(segments[-1].end_s, 9.0, places=0)
        self.assertTrue(all(os.path.getsize(s.path) > 0 for s in segments))
        graph.close()  # releases the camera: its folder is removed
        self.assertFalse(os.path.exists(camera.dir))

    def test_stop_pushes_the_last_chunk(self):
        camera = MediaSource(
            input_args=["-re", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10"], chunk_s=1, workdir=self.dir
        )
        graph = Graph([camera])
        segments = collect(graph, MediaSegment)
        camera.start()
        threading.Event().wait(2.5)
        camera.stop()
        graph.close()
        self.assertGreaterEqual(len(segments), 2)
        self.assertTrue(camera.finished.is_set())
        self.assertFalse(os.path.exists(camera.dir))

    def test_close_stops_a_running_camera(self):
        camera = MediaSource(
            input_args=["-re", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10"], chunk_s=1, workdir=self.dir
        )
        graph = Graph([camera])
        camera.start()
        threading.Event().wait(1.5)
        graph.close()  # without stop(): close() stops ffmpeg
        self.assertIsNotNone(camera._proc.poll())
        self.assertFalse(os.path.exists(camera.dir))


def seg(i, path=""):
    return MediaSegment(i, REALTIME, i * 4.0, i * 4.0 + 4, path=path)


class RingBufferTest(unittest.TestCase):
    def run_ring(self, hits, n=10, **options):
        """Segments 0..n-1 through a RingBuffer helper and matching DetectionResults."""
        ring = RingBuffer(**options)
        released = []
        for i in range(n):
            s = seg(i)
            released.extend(ring.on_segment(s))
            d = DetectionResult(
                s.index in hits,
                0.9 if s.index in hits else 0.1,
                {"x": 0.9 if s.index in hits else 0.1},
                ["x"],
                {},
                4.0,
                segment=s,
            )
            released.extend(ring.on_detection(d))
        ring.clear()
        return ring, [(s.index, s.mode) for s in released]

    def test_releases_the_buffer_then_live_until_idle(self):
        _, out = self.run_ring({3, 4}, buffer_s=8, idle_s=8)
        # 1, 2 were stored (8 s); 3 is the detection; 4 live; 5, 6 live until 8 s without one.
        self.assertEqual(out, [(1, BATCH), (2, BATCH), (3, REALTIME), (4, REALTIME), (5, REALTIME), (6, REALTIME)])

    def test_triggers_again(self):
        _, out = self.run_ring({1, 8}, buffer_s=4, idle_s=4)
        self.assertEqual(out, [(0, BATCH), (1, REALTIME), (2, REALTIME), (7, BATCH), (8, REALTIME), (9, REALTIME)])

    def test_nothing_detected_sends_nothing_and_deletes_old_files(self):
        d = tempfile.mkdtemp()
        try:
            paths = [os.path.join(d, "%d.mp4" % i) for i in range(4)]
            for p in paths:
                open(p, "wb").close()
            ring = RingBuffer(buffer_s=8)
            released = []
            for i, p in enumerate(paths):
                released.extend(ring.on_segment(seg(i, p)))
            ring.clear()
            self.assertEqual(released, [])
            self.assertEqual(os.listdir(d), [])  # dropped ones as they fell out, the rest on clear
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_without_trigger_everything_goes(self):
        _, out = self.run_ring(set(), n=3, trigger=False)
        self.assertEqual(out, [(0, REALTIME), (1, REALTIME), (2, REALTIME)])

    def test_released_segment_travels_as_a_segment(self):
        message = codec.encode(ReleasedSegment(MediaSegment(4, BATCH, 16.0, 20.0)))
        self.assertEqual(message["type"], "MediaSegment")
        ctx = codec.DecodeContext()
        got = codec.decode(message, ctx)
        ctx.cleanup()
        self.assertIsInstance(got, MediaSegment)
        self.assertEqual((got.index, got.mode), (4, BATCH))


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class TransportRingBufferTest(unittest.TestCase):
    def test_sender_waits_for_detection_node_and_sends_immediately_without_one(self):
        d = tempfile.mkdtemp()
        try:
            video = os.path.join(d, "in.mp4")
            make_video(video, 8)
            # Without DetectionNode: sends every segment immediately
            c_end, s_end = memory_pair()
            server_link = TransportNode(s_end, server=True)
            server = Graph([server_link])
            got_immediate = collect(server, MediaSegment)
            client_link = TransportNode(c_end, send=[MediaSegment, End])
            self.assertIsNone(client_link._ring)
            client = Graph([MediaSource(source=video, chunk_s=2, realtime=False, workdir=d), client_link])
            # _ring is created in setup() only if DetectionNode is in the graph
            self.assertIsNone(client_link._ring)
            client.nodes[0].start()
            client.nodes[0].wait(30)
            client.close()
            server_link.ended.wait(10)
            server.close()
            self.assertEqual(len(got_immediate), 4)

            # With DetectionNode: TransportNode enables RingBuffer and waits for detection
            c_end2, s_end2 = memory_pair()
            server_link2 = TransportNode(s_end2, server=True)
            server2 = Graph([server_link2])
            got_gated = collect(server2, MediaSegment)
            det = DetectionNode("person", IndexDetector({2}))
            client_link2 = TransportNode(c_end2, send=[MediaSegment, End], buffer_s=4, idle_s=4)
            client2 = Graph([MediaSource(source=video, chunk_s=2, realtime=False, workdir=d), det, client_link2])
            self.assertIsNotNone(client_link2._ring)
            client2.nodes[0].start()
            client2.nodes[0].wait(30)
            client2.close()
            server_link2.ended.wait(10)
            server2.close()
            # #0, #1 buffered (4s); #2 detected -> sends #0, #1 (batch), #2, #3 (realtime)
            self.assertEqual(
                [(s.index, s.mode) for s in got_gated], [(0, BATCH), (1, BATCH), (2, REALTIME), (3, REALTIME)]
            )
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class ObjectNamesDetectionTest(unittest.TestCase):
    def test_detects_on_segments_and_keeps_the_file(self):
        d = tempfile.mkdtemp()
        try:
            video = os.path.join(d, "in.mp4")
            make_video(video, 4)
            node = DetectionNode("person, dog", IndexDetector({0}))
            self.assertEqual(node.objects, ["person", "dog"])
            graph = Graph([node])
            out = collect(graph, DetectionResult)
            graph.push(MediaSegment(0, REALTIME, 0.0, 4.0, path=video))
            graph.close()
            self.assertTrue(out[0].detected)
            self.assertGreater(len(out[0].segment.frames), 0)
            self.assertTrue(os.path.exists(video))
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class ClientTest(unittest.TestCase):
    def test_client_sends_the_video_around_a_detection(self):
        d = tempfile.mkdtemp()
        try:
            video = os.path.join(d, "in.mp4")
            make_video(video, 12)
            client_end, server_end = memory_pair()
            server_link = TransportNode(server_end, server=True, send=[AgentResult])
            server = Graph([server_link], name="server")
            got = collect(server, MediaSegment)
            sizes = []
            server.subscribe(MediaSegment, lambda s: sizes.append(os.path.getsize(s.path)))
            received = []
            # 2 s chunks: 0..5; person in #3 -> 1, 2 (buffer 4 s) as batch, 3.. live until 2 s idle.
            client = Client(
                client_end,
                objects=["person"],
                detector=IndexDetector({3}),
                source=video,
                chunk_s=2,
                buffer_s=4,
                idle_s=2,
                realtime=False,
                on_receive=received.append,
                workdir=d,
            )
            done = threading.Thread(
                target=lambda: (server_link.ended.wait(30), server.push(AgentResult("ok", [])), server.close())
            )  # sends the AgentResult, then disconnects
            done.start()
            response = client.run(response_timeout=30)
            done.join()
            self.assertEqual([(s.index, s.mode) for s in got], [(1, BATCH), (2, BATCH), (3, REALTIME)])
            self.assertTrue(all(n > 0 for n in sizes))  # the media came along
            self.assertEqual(response.text, "ok")
            self.assertTrue(any(isinstance(i, AgentResult) for i in received))
            self.assertFalse(os.path.exists(server_link._ctx.dir))  # the server's received media is gone
            self.assertFalse(os.path.exists(client.camera.dir))  # and the client's chunks
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
