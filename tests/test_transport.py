"""TransportNode and its codec: two graphs, as on two machines. In-memory pair always; a real
WebSocket on localhost when `websockets` is installed."""

import os
import socket
import tempfile
import unittest

from visionloop import (
    AgentResult,
    Begin,
    ContextUpdate,
    DetectionResult,
    End,
    Graph,
    MediaSegment,
    Node,
    ToolRequest,
    ToolResponse,
    VisionResult,
)
from visionloop.agent import AgentNode, Tool
from visionloop.agent.node import EVENTS
from visionloop.transport import TransportNode, codec, memory_pair

try:
    import websockets  # noqa: F401

    HAVE_WS = True
except ImportError:
    HAVE_WS = False


def seg(i):
    return MediaSegment(i, "batch", i * 4.0, i * 4.0 + 4)


def detection(s, label="person", p=0.9):
    return DetectionResult(p >= 0.5, p, {label: p, "nothing": 1 - p}, [label], {}, 4.0, segment=s)


class FakeModel:
    def __init__(self):
        self.prompts = []

    def chat(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return "Planned.", [], {"s": 0.0}


def roundtrip(obj):
    ctx = codec.DecodeContext()
    try:
        return codec.decode(codec.encode(obj), ctx), ctx
    except Exception:
        ctx.cleanup()
        raise


class CodecTest(unittest.TestCase):
    def test_results_round_trip(self):
        d, ctx = roundtrip(detection(seg(3)))
        self.assertEqual((d.segment.index, d.segment.start_s, d.short()), (3, 12.0, "person (p=0.90)"))
        self.assertTrue(d.detect_bounding_box)
        self.assertIsInstance(d.segment, MediaSegment)  # rebuilt from its metadata, without the media
        self.assertEqual(d.segment.path, "")
        boxed = DetectionResult(
            True,
            0.9,
            {"person": 0.9},
            ["person"],
            {"boxes": [{"label": "person", "confidence": 0.9, "box": [1, 2, 3, 4], "time": 0.0}]},
            4.0,
            segment=seg(0),
            detect_bounding_box=True,
        )
        boxed_rt, ctx_b = roundtrip(boxed)
        ctx_b.cleanup()
        self.assertTrue(boxed_rt.detect_bounding_box)
        self.assertEqual(boxed_rt.objects()[0]["box"], [1, 2, 3, 4])
        v, ctx_v = roundtrip(VisionResult("A man waves.", seg(1), detection(seg(1))))
        ctx_v.cleanup()
        self.assertEqual((v.text, v.detection.short(), v.segment.index), ("A man waves.", "person (p=0.90)", 1))
        r, ctx_r = roundtrip(ToolResponse("c1", "send_alert", {"message": "hi"}, {"delivered": True}))
        ctx_r.cleanup()
        self.assertEqual((r.name, r.result), ("send_alert", {"delivered": True}))
        end, ctx_e = roundtrip(End("client"))
        ctx_e.cleanup()
        self.assertEqual(end.graph, "client")
        with self.assertRaises(TypeError):
            TransportNode(memory_pair()[0], send=[Begin])  # each graph has its own
        ctx.cleanup()

    def test_media_travels(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            payload = b"\x00\x00\x00\x18ftypmp42" + os.urandom(1000)
            f.write(payload)
        s = MediaSegment(0, "realtime", 0.0, 4.0, path=f.name)
        wire = codec.encode(s)
        self.assertIsInstance(wire, bytes)
        self.assertTrue(wire.endswith(payload))  # binary payload, not base64
        ctx = codec.DecodeContext()
        try:
            got = codec.decode(wire, ctx)
            with open(got.path, "rb") as a:
                self.assertEqual(a.read(), payload)
        finally:
            os.remove(f.name)
            ctx.cleanup()


class Detector(Node):
    """Client side: turns segments into detections (stands in for a real detector)."""

    def setup(self):
        self.subscribe(MediaSegment, lambda s: self.publish(detection(s)))


def run_distributed(client_transport, server_transport):
    """Client: segments -> detections -> sent. Server: detections -> AgentNode -> AgentResult -> sent back."""
    llm = FakeModel()
    server_node = TransportNode(server_transport, server=True, send=[AgentResult, ContextUpdate])
    llm_node = AgentNode(llm, "system", events=EVENTS)
    server = Graph([server_node, llm_node], name="server")
    client_node = TransportNode(client_transport, send=[DetectionResult, End])
    client = Graph([Detector(), client_node], name="client")
    for i in range(3):
        client.push(seg(i))
    client.end(10)  # its End goes to the server; the link stays open
    assert server_node.ended.wait(10), "the server never got End"
    server.close(10)  # the AgentNode answers; the AgentResult goes back, then the link closes
    response = client_node.wait(AgentResult, timeout=10)
    lines = [u.line for u in client_node._received if isinstance(u, ContextUpdate)]
    client.close(10)
    assert not os.path.exists(client_node._ctx.dir) and not os.path.exists(server_node._ctx.dir)
    return llm, response, lines


class TransportTest(unittest.TestCase):
    def test_detections_to_server_response_back(self):
        a, b = memory_pair()
        llm, response, lines = run_distributed(a, b)
        self.assertEqual(response.text, "Planned.")
        self.assertIn(
            '<detection start="00:04" end="00:08" mode="batch">person (p=0.90)</detection>', llm.prompts[0]
        )  # the client's detections, in context
        self.assertEqual(len(lines), 3)  # and the server's lines came back

    def test_received_items_are_not_echoed(self):
        a, b = memory_pair()
        got_back = []
        node_a = TransportNode(a, send=[DetectionResult])
        g_a = Graph([node_a])
        node_b = TransportNode(b, server=True, send=[DetectionResult])  # forwards the same type
        g_b = Graph([node_b])
        g_b.subscribe(DetectionResult, lambda d: got_back.append("b"))
        g_a.subscribe(DetectionResult, lambda d: got_back.append("a"))
        sent = detection(seg(0))
        g_a.publish(sent)
        received = node_b.wait(DetectionResult, timeout=5)
        g_a.close(5), g_b.close(5)
        self.assertEqual(sorted(got_back), ["a", "b"])  # b got it once and didn't send it back to a
        self.assertIsNone(sent.source)  # the app published it from outside
        self.assertIs(received.source, node_b)  # on the peer: the TransportNode that pushed it

    def test_source_is_never_serialized(self):
        d = detection(seg(0))
        d.source = object()
        message = codec.encode(d)
        self.assertNotIn("source", message["data"])
        message = codec.encode(AgentResult("ok", [], source=object()))
        self.assertNotIn("source", message["data"])

    @unittest.skipUnless(HAVE_WS, "needs websockets")
    def test_over_a_real_websocket(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = "ws://127.0.0.1:%d" % port
        llm, response, lines = run_distributed(url, url)
        self.assertEqual(response.text, "Planned.")
        self.assertIn("person (p=0.90)", llm.prompts[0])

    @unittest.skipUnless(HAVE_WS, "needs websockets")
    def test_websocket_reconnects_after_drop(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = "ws://127.0.0.1:%d" % port
        server_node = TransportNode(url, server=True, send=[])
        server = Graph([server_node], name="server")
        client_node = TransportNode(url, send=[DetectionResult], reconnect_delay_s=0.05, max_reconnect_delay_s=0.2)
        client = Graph([client_node], name="client")
        try:
            self.assertTrue(client_node.wait_connected(5))
            self.assertTrue(server_node.wait_connected(5))
            client.publish(detection(seg(0)))
            self.assertIsNotNone(server_node.wait(DetectionResult, timeout=5))

            # Drop the server's active WebSocket; client should reconnect and deliver new messages
            server_node.transport._ws.close()
            import time

            time.sleep(0.15)
            client.publish(detection(seg(1)))
            deadline = time.monotonic() + 5
            while len(server_node.received(DetectionResult)) < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual([d.segment.index for d in server_node.received(DetectionResult)], [0, 1])
        finally:
            client.close(5)
            server.close(5)

    def test_receive_validation(self):
        with self.assertRaises(TypeError):
            TransportNode(memory_pair()[0], receive=[Begin])
        with self.assertRaises(TypeError):
            TransportNode(memory_pair()[0], receive=[object])

    def test_locally_published_segment_forwarded_to_requesting_peer(self):
        a, b = memory_pair()
        server_node = TransportNode(b, server=True, send=[])
        server = Graph([server_node], name="server")
        viewer_node = TransportNode(a, receive=[MediaSegment])
        viewer = Graph([viewer_node], name="viewer")
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                payload = b"\x00\x00\x00\x18ftypmp42" + os.urandom(256)
                f.write(payload)
            try:
                import time

                time.sleep(0.05)  # let _request arrive at server
                server.push(MediaSegment(0, "realtime", 0.0, 4.0, path=f.name))
                got = viewer_node.wait(MediaSegment, timeout=5)
                self.assertIsNotNone(got)
                with open(got.path, "rb") as rf:
                    self.assertEqual(rf.read(), payload)
            finally:
                os.remove(f.name)
        finally:
            viewer.close(5)
            server.close(5)

    @unittest.skipUnless(HAVE_WS, "needs websockets")
    def test_viewer_receives_forwarded_segments_and_events(self):
        import time

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = "ws://127.0.0.1:%d" % port

        class ToolModel:
            def chat(self, messages, *, tools=None, **kw):
                if messages[-1]["role"] == "tool":
                    return "Alerted.", [], {"s": 0.0}
                return "", [{"id": "c1", "name": "ping", "arguments": {"msg": "hi"}}], {"s": 0.0}

        ping = Tool(
            "ping", "Ping.", {"type": "object", "properties": {"msg": {"type": "string"}}}, lambda a: {"ok": True}
        )
        server_node = TransportNode(url, server=True, send=[ContextUpdate, ToolRequest, ToolResponse, AgentResult])
        llm_node = AgentNode(ToolModel(), "system", toolset=[ping], events=(DetectionResult,), require_detection=False)

        class ServerDetector(Node):
            def setup(self):
                self.subscribe(MediaSegment, lambda s: self.publish(detection(s)))

        server = Graph([server_node, ServerDetector(), llm_node], name="server")
        pub_node = TransportNode(url, send=[MediaSegment, End])
        pub = Graph([pub_node], name="publisher")
        viewer_node = TransportNode(url, receive=[MediaSegment])
        viewer = Graph([viewer_node], name="viewer")

        try:
            self.assertTrue(pub_node.wait_connected(5))
            self.assertTrue(viewer_node.wait_connected(5))
            time.sleep(0.05)  # let viewer's _request reach the server

            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                payload = b"\x00\x00\x00\x18ftypmp42" + os.urandom(512)
                f.write(payload)
            try:
                pub.push(MediaSegment(0, "realtime", 0.0, 4.0, path=f.name))
                got_seg = viewer_node.wait(MediaSegment, timeout=5)
                self.assertIsNotNone(got_seg)
                with open(got_seg.path, "rb") as rf:
                    self.assertEqual(rf.read(), payload)
                self.assertEqual(pub_node.received(MediaSegment), [])  # not echoed back to publisher

                pub.end(10)
                self.assertTrue(server_node.ended.wait(10))
                server.close(10)

                for node in (pub_node, viewer_node):
                    res = node.wait(AgentResult, timeout=10)
                    self.assertIsNotNone(res)
                    self.assertEqual(res.text, "Alerted.")
                    self.assertEqual(len(node.received(ToolRequest)), 1)
                    self.assertEqual(len(node.received(ToolResponse)), 1)
                    self.assertEqual(len(node.received(ContextUpdate)), 1)
            finally:
                os.remove(f.name)
        finally:
            pub.close(5)
            viewer.close(5)
            server.close(5)

    @unittest.skipUnless(HAVE_WS, "needs websockets")
    def test_websocket_auth_with_url_token_and_option(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        base_url = "ws://127.0.0.1:%d" % port
        server_node = TransportNode(base_url + "?token=secret", server=True, send=[AgentResult])
        server = Graph([server_node], name="server")
        good_url_node = TransportNode(base_url + "?key=secret", send=[DetectionResult])
        good_url = Graph([good_url_node], name="good_url")
        good_opt_node = TransportNode(base_url, token="secret", send=[DetectionResult])
        good_opt = Graph([good_opt_node], name="good_opt")
        bad_node = TransportNode(base_url + "?token=wrong", send=[DetectionResult])
        bad = Graph([bad_node], name="bad")
        no_auth_node = TransportNode(base_url, send=[DetectionResult])
        no_auth = Graph([no_auth_node], name="no_auth")
        try:
            self.assertTrue(good_url_node.wait_connected(5))
            self.assertTrue(good_opt_node.wait_connected(5))
            self.assertTrue(bad_node.closed.wait(5))
            self.assertFalse(bad_node.wait_connected(0.1))
            self.assertTrue(no_auth_node.closed.wait(5))
            self.assertFalse(no_auth_node.wait_connected(0.1))
            good_url.publish(detection(seg(0)))
            self.assertIsNotNone(server_node.wait(DetectionResult, timeout=5))
        finally:
            no_auth.close(5)
            bad.close(5)
            good_opt.close(5)
            good_url.close(5)
            server.close(5)

    @unittest.skipUnless(HAVE_WS, "needs websockets")
    def test_streaming_media_chunks_forwarded_before_complete(self):
        import time

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = "ws://127.0.0.1:%d" % port

        server_node = TransportNode(url, server=True, send=[ContextUpdate], chunk_bytes=128)
        server = Graph([server_node], name="server")
        pub_node = TransportNode(url, send=[MediaSegment], chunk_bytes=128)
        pub = Graph([pub_node], name="publisher")
        viewer_node = TransportNode(url, receive=[MediaSegment], chunk_bytes=128)
        viewer = Graph([viewer_node], name="viewer")
        try:
            self.assertTrue(pub_node.wait_connected(5))
            self.assertTrue(viewer_node.wait_connected(5))
            time.sleep(0.05)

            payload = b"\x00\x00\x00\x18ftypmp42" + os.urandom(600)
            header = {"type": "MediaSegment", "data": codec.segment_meta(seg(0))}
            chunk0 = codec.pack_binary(
                {"type": "_chunk", "id": "s1", "seq": 0, "done": False, "header": header},
                payload[:128],
            )
            chunk1 = codec.pack_binary(
                {"type": "_chunk", "id": "s1", "seq": 1, "done": True},
                payload[128:],
            )

            # Send only chunk 0: viewer must start receiving it before chunk 1 is sent
            pub_node.transport.send(chunk0)
            deadline = time.monotonic() + 5
            while not viewer_node._in_flight and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(viewer_node._in_flight)
            self.assertEqual(server_node.received(MediaSegment), [])
            self.assertEqual(viewer_node.received(MediaSegment), [])

            # Finish the segment with chunk 1
            pub_node.transport.send(chunk1)
            got = viewer_node.wait(MediaSegment, timeout=5)
            self.assertIsNotNone(got)
            with open(got.path, "rb") as rf:
                self.assertEqual(rf.read(), payload)
        finally:
            pub.close(5)
            viewer.close(5)
            server.close(5)

    def test_events_prioritized_between_media_chunks(self):
        from visionloop.transport.transports import _WebSocketPeer

        sent = []

        class FakeWS:
            def send(self, item):
                sent.append(item)

        peer = _WebSocketPeer(FakeWS())
        peer.enqueue(b"chunk0")
        peer.enqueue(b"chunk1")
        peer.enqueue('{"type":"ToolRequest"}')

        # Simulate _send_loop draining order: event must go before media chunks
        order = []
        while peer.has_pending():
            if not peer.event_outbox.empty():
                order.append(peer.event_outbox.get_nowait())
            elif not peer.media_outbox.empty():
                order.append(peer.media_outbox.get_nowait())
        self.assertEqual(order, ['{"type":"ToolRequest"}', b"chunk0", b"chunk1"])


class TraceTest(unittest.TestCase):
    def test_trace_logs_events_and_handlers(self):
        with self.assertLogs("visionloop.trace", level="INFO") as logs:
            g = Graph([Detector()], name="g", trace=True)
            g.push(seg(5))
            g.close(5)
        text = "\n".join(logs.output)
        self.assertIn("push MediaSegment #5 (from outside)", text)
        self.assertIn("publish MediaSegment #5 (by queue)", text)
        self.assertIn("Detector handled MediaSegment", text)
        self.assertIn("publish DetectionResult #5 person (p=0.90) (by Detector)", text)
        self.assertIn("publish Begin (by the graph)", text)
        self.assertIn("publish End (by the graph)", text)

    def test_env_var_turns_it_on(self):
        os.environ["TRACE"] = "1"
        try:
            g = Graph([], name="t")
            self.assertTrue(g.trace)
            g.cancel(wait=True)
        finally:
            del os.environ["TRACE"]
        g = Graph([], name="t2")
        self.assertFalse(g.trace)
        g.cancel(wait=True)


if __name__ == "__main__":
    unittest.main()
