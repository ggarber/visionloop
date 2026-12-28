import logging
import os
import threading
import uuid

from ..data import Begin, DetectionResult, End, MediaSegment
from ..detection.node import DetectionNode
from ..graph import Node
from ..media.ringbuffer import RingBuffer
from . import codec
from .transports import Transport, open_transport

log = logging.getLogger(__name__)


class TransportNode(Node):
    """Connects this graph to graphs in other processes, so the steps of one agent can run on
    different machines: e.g. a camera that decodes and detects, a server that describes and plans,
    and a viewer that watches the video and events. The same node is used on all sides;
    `server=True` only means it listens for peers instead of connecting to one.

    - Data of the types in `send` that is published in this graph is sent to connected peers.
    - Data of the types in `receive` is requested from the peer on connect (e.g.
      `receive=[MediaSegment]` on a viewer so the server forwards segments it receives in its
      graph, without needing to list `MediaSegment` in the server's `send`).
    - When `server=True` has multiple peers connected, data received from one peer is pushed into
      this graph and forwarded to any other peer that wants it (via `send` or `receive`), never
      echoed back to the sender.
    - Data a peer sends is pushed into this graph, so local nodes handle it like their own, with
      `source` set to this node.
    - `End` is special: the peer's is not pushed (each graph publishes its own) and is not
      forwarded to other peers. It sets `ended`; the side that receives it ends or closes its
      graph when it wants (graph.end() / close() then publishes this graph's End, e.g. so an
      AgentNode answers). `Begin` is never sent or requested.
    - `wait(Type, timeout)` returns the first item of that type received from a peer, even
      after this graph has closed (e.g. the server's AgentResult, on the client).
    - `close()` (called by graph.close()) sends what is still queued, then disconnects and removes
      the received media files. So a client ends its graph (graph.end()), waits for the server's
      answer (wait(AgentResult)), and only then closes it; a server waits for `ended`, then closes
      its graph: its answer is published and sent before the link closes.

    `on_receive(item)` is called with everything received, on the transport's thread, before it is
    pushed (e.g. to print the server's answers on a client).

    `transport` is a URL (ws://host:port; see transports.open_transport) or a Transport.
    Media travels too: segments as binary frames carrying their video file (see codec.py).
    """

    def __init__(
        self,
        transport,
        server=False,
        send=(),
        receive=(),
        workdir=None,
        name=None,
        on_receive=None,
        chunk_bytes=64 * 1024,
        buffer_s=8.0,
        idle_s=15.0,
        delete=True,
        **options,
    ):
        self.transport = transport if isinstance(transport, Transport) else open_transport(transport, server, **options)
        self.server = server
        self.send_types = tuple(send)
        for t in self.send_types:
            if t is Begin:
                raise TypeError("Begin can't be sent: every graph publishes its own")
            if not codec.can_send(t):
                raise TypeError("%s can't be sent: register a codec with visionloop.transport.register" % t.__name__)
        self.receive_types = tuple(receive)
        for t in self.receive_types:
            if t is Begin:
                raise TypeError("Begin can't be requested: every graph publishes its own")
            if codec.wire_name(t) is None:
                raise TypeError(
                    "%s can't be requested: register a codec with visionloop.transport.register" % t.__name__
                )
        self.name = name or ("TransportNode(server)" if server else "TransportNode")
        self.ended = threading.Event()  # the peer's End arrived
        self.closed = threading.Event()  # the peer is gone
        self._received = []
        self._cond = threading.Condition()
        self._peers_lock = threading.Lock()
        self._peer_requests = {}  # peer -> set of wire type names
        self._sub_lock = threading.Lock()
        self._subscribed_types = set(self.send_types)
        self.chunk_bytes = chunk_bytes or 0
        self._in_flight = {}  # (peer, stream_id) -> {"header", "path", "fh", "targets"}
        self._in_flight_lock = threading.Lock()
        self._ctx = codec.DecodeContext(workdir)
        self.on_receive = on_receive
        self.buffer_s = buffer_s
        self.idle_s = idle_s
        self.delete = delete
        self._ring = None

    def setup(self):
        has_detector = self.graph is not None and any(isinstance(n, DetectionNode) for n in self.graph.nodes)
        sends_media = not self.server and any(issubclass(MediaSegment, t) for t in self.send_types)
        if sends_media and has_detector:
            self._ring = RingBuffer(buffer_s=self.buffer_s, idle_s=self.idle_s, trigger=True, delete=self.delete)
        for t in self.send_types:
            if self._ring is not None and t is MediaSegment:
                self.subscribe(MediaSegment, self._on_media_segment)
            elif self._ring is not None and t is End:
                self.subscribe(End, self._on_end)
            else:
                self.subscribe(t, self._forward)
        if self._ring is not None:
            self.subscribe(DetectionResult, self._on_detection)
            if End not in self.send_types:
                self.subscribe(End, self._on_end)
        if hasattr(self.transport, "on_connect"):
            self.transport.on_connect = self._on_connect
        if hasattr(self.transport, "on_disconnect"):
            self.transport.on_disconnect = self._on_disconnect
        self.transport.start(self._on_message, self._on_close)

    def _on_media_segment(self, seg):
        if seg.source is self or self._ring is None:
            return
        for released in self._ring.on_segment(seg):
            self._forward(released)

    def _on_detection(self, d):
        if d.source is self or self._ring is None:
            return
        for released in self._ring.on_detection(d):
            self._forward(released)

    def _on_end(self, end):
        if self._ring is not None:
            self._ring.clear()
        if End in self.send_types:
            self._forward(end)

    # -- peer subscriptions ------------------------------------------------------
    def _on_connect(self, peer):
        if self.receive_types:
            names = [codec.wire_name(t) for t in self.receive_types]
            self.transport.send({"type": "_request", "data": {"types": names}}, peer=peer)

    def _on_disconnect(self, peer):
        with self._peers_lock:
            self._peer_requests.pop(peer, None)
        with self._in_flight_lock:
            stale = [k for k in self._in_flight if k[0] is peer]
            entries = [self._in_flight.pop(k) for k in stale]
        for entry in entries:
            try:
                entry["fh"].close()
            except Exception:
                pass
            try:
                os.remove(entry["path"])
            except OSError:
                pass

    def _handle_request(self, peer, type_names):
        with self._peers_lock:
            self._peer_requests[peer] = set(type_names)
        for name in type_names:
            cls = codec.resolve(name)
            if cls is None:
                continue
            with self._sub_lock:
                if cls not in self._subscribed_types:
                    self._subscribed_types.add(cls)
                    if self.graph is not None:
                        self.subscribe(cls, self._forward)

    def _wants_cls(self, peer, cls):
        if any(issubclass(cls, t) for t in self.send_types):
            return True
        with self._peers_lock:
            req = self._peer_requests.get(peer)
        if not req:
            return False
        wname = codec.wire_name(cls)
        return wname is not None and wname in req

    def _wants(self, peer, item):
        return self._wants_cls(peer, type(item))

    # -- this graph -> peer ------------------------------------------------------
    def _send_wire(self, wire, targets=None):
        if self.chunk_bytes and isinstance(wire, bytes) and len(wire) > self.chunk_bytes:
            header, payload = codec.split_binary(wire)
            sid = uuid.uuid4().hex[:12]
            step = self.chunk_bytes
            total = len(payload)
            for seq, offset in enumerate(range(0, max(total, 1), step)):
                part = payload[offset : offset + step]
                done = offset + step >= total
                chunk_header = {"type": "_chunk", "id": sid, "seq": seq, "done": done}
                if seq == 0:
                    chunk_header["header"] = header
                frame = codec.pack_binary(chunk_header, part)
                if targets is None:
                    self.transport.send(frame)
                else:
                    for p in targets:
                        self.transport.send(frame, peer=p)
            return
        if targets is None:
            self.transport.send(wire)
        else:
            for p in targets:
                self.transport.send(wire, peer=p)

    def _forward(self, item):
        # What the peer sent was pushed with source=self, and a node never receives its own events,
        # so it isn't sent back. The check covers events re-published by hand.
        if item.source is self:
            return
        peers = self.transport.peers() if hasattr(self.transport, "peers") else None
        if not peers:
            if isinstance(item, self.send_types):
                self._send_wire(codec.encode(item))
            return
        targets = [p for p in peers if self._wants(p, item)]
        if not targets:
            return
        self._send_wire(codec.encode(item), targets)

    # -- peer -> this graph --------------------------------------------------------
    def _deliver_item(self, item):
        item.source = self  # `source` never travels: here it is this node
        with self._cond:
            self._received.append(item)
            self._cond.notify_all()
        if self.on_receive is not None:
            try:
                self.on_receive(item)
            except Exception:
                log.exception("on_receive failed")
        if isinstance(item, End):
            self.ended.set()
            return False
        self.graph.push(item, source=self)
        return True

    def _handle_chunk(self, raw_frame, header, payload, peer):
        sid = header["id"]
        key = (peer, sid)
        seq = header.get("seq", 0)
        done = bool(header.get("done"))
        if seq == 0:
            inner_header = header["header"]
            cls = codec.resolve(inner_header.get("type"))
            targets = (
                [p for p in self.transport.peers() if p is not peer and cls is not None and self._wants_cls(p, cls)]
                if hasattr(self.transport, "peers")
                else []
            )
            for p in targets:
                self.transport.send(raw_frame, peer=p)
            path, fh = self._ctx.open_file()
            fh.write(payload)
            entry = {"header": inner_header, "path": path, "fh": fh, "targets": targets}
            if not done:
                with self._in_flight_lock:
                    self._in_flight[key] = entry
                return
        else:
            with self._in_flight_lock:
                entry = self._in_flight.pop(key, None) if done else self._in_flight.get(key)
            if entry is None:
                return
            for p in entry["targets"]:
                self.transport.send(raw_frame, peer=p)
            entry["fh"].write(payload)
            if not done:
                return
        entry["fh"].close()
        item = codec.decode_streamed(entry["header"], entry["path"], self._ctx)
        self._deliver_item(item)

    def _on_message(self, message, peer=None):
        if isinstance(message, dict) and message.get("type") == "_request":
            types = tuple((message.get("data") or {}).get("types") or ())
            self._handle_request(peer, types)
            return
        if isinstance(message, (bytes, bytearray, memoryview)):
            header, payload = codec.split_binary(message)
            if header.get("type") == "_chunk":
                self._handle_chunk(bytes(message), header, payload, peer)
                return
        item = codec.decode(message, self._ctx)
        if not self._deliver_item(item):
            return
        if hasattr(self.transport, "peers"):
            targets = [p for p in self.transport.peers() if p is not peer and self._wants(p, item)]
            if targets:
                self._send_wire(codec.encode(item), targets)

    def _on_close(self):
        self.closed.set()
        with self._cond:
            self._cond.notify_all()

    def wait(self, data_type, timeout=None):
        """The first item of `data_type` received from the peer, or None on timeout or if the peer
        went away without sending one."""
        with self._cond:
            ok = self._cond.wait_for(
                lambda: any(isinstance(i, data_type) for i in self._received) or self.closed.is_set(), timeout
            )
            if not ok:
                return None
            return next((i for i in self._received if isinstance(i, data_type)), None)

    def received(self, data_type=object):
        """Everything of `data_type` received from the peer so far, in order."""
        with self._cond:
            return [i for i in self._received if isinstance(i, data_type)]

    def wait_connected(self, timeout=None):
        return self.transport.wait_connected(timeout)

    def close(self):
        """Sends what is still queued, then disconnects and removes received media files. Called
        by graph.close(); calling it again does nothing."""
        if getattr(self, "_closed_once", False):
            return
        self._closed_once = True
        self.transport.close()
        with self._in_flight_lock:
            entries = list(self._in_flight.values())
            self._in_flight.clear()
        for entry in entries:
            try:
                entry["fh"].close()
            except Exception:
                pass
        self._ctx.cleanup()
        if self._ring is not None:
            self._ring.clear()
