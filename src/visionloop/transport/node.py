import logging
import threading

from ..data import Begin, End
from ..graph import Node
from . import codec
from .transports import Transport, open_transport

log = logging.getLogger(__name__)


class TransportNode(Node):
    """Connects this graph to a graph in another process, so the steps of one agent can run on
    different machines: e.g. a camera that decodes and detects, and a server that describes and
    plans. The same node is used on both sides; `server=True` only means it listens for the peer
    instead of connecting to it.

    - Data of the types in `send` that is published in this graph is sent to the peer.
    - Data the peer sends is pushed into this graph, so local nodes handle it like their own, with
      `source` set to this node. It is never sent back (a node never receives its own events), so
      both sides can forward the same types without echoing.
    - `End` is special: the peer's is not pushed (each graph publishes its own). It sets `ended`;
      the side that receives it ends or closes its graph when it wants (graph.end() / close()
      then publishes this graph's End, e.g. so an AgentNode answers). `Begin` is never sent.
    - `wait(Type, timeout)` returns the first item of that type received from the peer, even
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

    def __init__(self, transport, server=False, send=(), workdir=None, name=None, on_receive=None, **options):
        self.transport = transport if isinstance(transport, Transport) else open_transport(transport, server, **options)
        self.server = server
        self.send_types = tuple(send)
        for t in self.send_types:
            if t is Begin:
                raise TypeError("Begin can't be sent: every graph publishes its own")
            if not codec.can_send(t):
                raise TypeError("%s can't be sent: register a codec with visionloop.transport.register" % t.__name__)
        self.name = name or ("TransportNode(server)" if server else "TransportNode")
        self.ended = threading.Event()   # the peer's End arrived
        self.closed = threading.Event()  # the peer is gone
        self._received = []
        self._cond = threading.Condition()
        self._ctx = codec.DecodeContext(workdir)
        self.on_receive = on_receive

    def setup(self):
        for t in self.send_types:
            self.subscribe(t, self._forward)
        self.transport.start(self._on_message, self._on_close)

    # -- this graph -> peer ------------------------------------------------------
    def _forward(self, item):
        # What the peer sent was pushed with source=self, and a node never receives its own events,
        # so it isn't sent back. The check covers events re-published by hand.
        if item.source is self:
            return
        self.transport.send(codec.encode(item))

    # -- peer -> this graph --------------------------------------------------------
    def _on_message(self, message):
        item = codec.decode(message, self._ctx)
        item.source = self   # `source` never travels: here it is this node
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

    def _on_close(self):
        self.closed.set()
        with self._cond:
            self._cond.notify_all()

    def wait(self, data_type, timeout=None):
        """The first item of `data_type` received from the peer, or None on timeout or if the peer
        went away without sending one."""
        with self._cond:
            ok = self._cond.wait_for(lambda: any(isinstance(i, data_type) for i in self._received)
                                     or self.closed.is_set(), timeout)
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
