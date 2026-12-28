import logging
import threading

from ..data import Begin, End
from ..graph import Node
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
        self, transport, server=False, send=(), receive=(), workdir=None, name=None, on_receive=None, **options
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
        self._ctx = codec.DecodeContext(workdir)
        self.on_receive = on_receive

    def setup(self):
        for t in self.send_types:
            self.subscribe(t, self._forward)
        if hasattr(self.transport, "on_connect"):
            self.transport.on_connect = self._on_connect
        if hasattr(self.transport, "on_disconnect"):
            self.transport.on_disconnect = self._on_disconnect
        self.transport.start(self._on_message, self._on_close)

    # -- peer subscriptions ------------------------------------------------------
    def _on_connect(self, peer):
        if self.receive_types:
            names = [codec.wire_name(t) for t in self.receive_types]
            self.transport.send({"type": "_request", "data": {"types": names}}, peer=peer)

    def _on_disconnect(self, peer):
        with self._peers_lock:
            self._peer_requests.pop(peer, None)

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

    def _wants(self, peer, item):
        if isinstance(item, self.send_types):
            return True
        with self._peers_lock:
            req = self._peer_requests.get(peer)
        if not req:
            return False
        wname = codec.wire_name(type(item))
        return wname is not None and wname in req

    # -- this graph -> peer ------------------------------------------------------
    def _forward(self, item):
        # What the peer sent was pushed with source=self, and a node never receives its own events,
        # so it isn't sent back. The check covers events re-published by hand.
        if item.source is self:
            return
        peers = self.transport.peers() if hasattr(self.transport, "peers") else None
        if not peers:
            if isinstance(item, self.send_types):
                self.transport.send(codec.encode(item))
            return
        targets = [p for p in peers if self._wants(p, item)]
        if not targets:
            return
        wire = codec.encode(item)
        for p in targets:
            self.transport.send(wire, peer=p)

    # -- peer -> this graph --------------------------------------------------------
    def _on_message(self, message, peer=None):
        if isinstance(message, dict) and message.get("type") == "_request":
            types = tuple((message.get("data") or {}).get("types") or ())
            self._handle_request(peer, types)
            return
        item = codec.decode(message, self._ctx)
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
            return
        self.graph.push(item, source=self)
        if hasattr(self.transport, "peers"):
            targets = [p for p in self.transport.peers() if p is not peer and self._wants(p, item)]
            if targets:
                wire = codec.encode(item)
                for p in targets:
                    self.transport.send(wire, peer=p)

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
        self._ctx.cleanup()
