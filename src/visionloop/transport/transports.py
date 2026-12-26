"""Transports: how two TransportNodes exchange messages. A transport moves JSON-friendly dicts
both ways between exactly two peers; one side listens (server=True), the other connects.

  - WebSocketTransport  ws://host:port
  - MemoryTransport     two ends in one process, for tests (memory_pair())

Other transports (WebRTC data channels, MQTT, ...) implement the same four methods and are picked
by URL scheme in `open_transport`.
"""

import json
import logging
import queue
import threading
import time
from urllib.parse import urlsplit

log = logging.getLogger(__name__)


class Transport:
    def start(self, on_message, on_close):
        """Starts delivering the peer's messages to `on_message(dict)` (on the transport's own
        thread); `on_close()` is called once when the peer is gone."""
        raise NotImplementedError

    def send(self, message):
        """Sends a dict; queued until the peer is connected."""
        raise NotImplementedError

    def wait_connected(self, timeout=None):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError


def _dumps(message):
    return json.dumps(message, default=str, separators=(",", ":"))


class WebSocketTransport(Transport):
    """One WebSocket between two peers. `server=True` listens on the URL's host and port and talks
    to the first client that connects; otherwise it connects to the URL, retrying for
    `connect_timeout_s` while the server starts."""

    def __init__(self, url, server=False, connect_timeout_s=30.0, max_message_bytes=64 * 1024 * 1024):
        parts = urlsplit(url)
        if parts.scheme not in ("ws", "wss"):
            raise ValueError("WebSocketTransport needs a ws:// or wss:// URL, got %r" % url)
        self.url, self.server = url, server
        self.host, self.port = parts.hostname or "0.0.0.0", parts.port or (443 if parts.scheme == "wss" else 80)
        self.connect_timeout_s = connect_timeout_s
        self.max_message_bytes = max_message_bytes
        self._ws = None
        self._server = None
        self._outbox = queue.Queue()
        self._connected = threading.Event()
        self._closed = threading.Event()

    # -- connection -------------------------------------------------------------
    def start(self, on_message, on_close):
        self._on_message, self._on_close = on_message, on_close
        target = self._serve if self.server else self._connect
        threading.Thread(target=target, name="ws-transport", daemon=True).start()

    def _serve(self):
        from websockets.sync.server import serve

        def handler(ws):
            if self._connected.is_set():  # one peer per transport
                ws.close(1013, "busy: this TransportNode already has a peer")
                return
            self._attach(ws)
            self._receive(ws)

        with serve(handler, self.host, self.port, max_size=self.max_message_bytes) as server:
            self._server = server
            log.info("TransportNode listening on ws://%s:%d", self.host, self.port)
            server.serve_forever()

    def _connect(self):
        from websockets.sync.client import connect

        deadline = time.monotonic() + self.connect_timeout_s
        while not self._closed.is_set():
            try:
                with connect(self.url, max_size=self.max_message_bytes, open_timeout=5) as ws:
                    self._attach(ws)
                    self._receive(ws)
                return
            except OSError as e:
                if self._connected.is_set():  # the connection was lost after it was up
                    self._finish()
                    return
                if time.monotonic() > deadline:
                    log.warning("Could not connect to %s: %s", self.url, e)
                    self._finish()
                    return
                time.sleep(0.5)

    def _attach(self, ws):
        self._ws = ws
        self._connected.set()
        log.info("TransportNode connected: %s", self.url)
        threading.Thread(target=self._send_loop, name="ws-transport-send", daemon=True).start()

    def wait_connected(self, timeout=None):
        return self._connected.wait(timeout)

    # -- messages -----------------------------------------------------------------
    def _receive(self, ws):
        from websockets.exceptions import ConnectionClosed

        try:
            for raw in ws:
                try:
                    msg = bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else json.loads(raw)
                    self._on_message(msg)
                except Exception:
                    log.exception("TransportNode: could not handle a message")
        except ConnectionClosed:
            pass
        self._finish()

    def send(self, message):
        raw = bytes(message) if isinstance(message, (bytes, bytearray, memoryview)) else _dumps(message)
        self._outbox.put(raw)

    def _send_loop(self):
        from websockets.exceptions import ConnectionClosed

        while True:
            raw = self._outbox.get()
            if raw is None:
                return
            try:
                self._ws.send(raw)
            except ConnectionClosed:
                return

    def _finish(self):
        if not self._closed.is_set():
            self._closed.set()
            self._on_close()

    def close(self, timeout=10.0):
        """Sends what is queued, then closes."""
        if self._connected.is_set():
            deadline = time.monotonic() + timeout
            while not self._outbox.empty() and time.monotonic() < deadline:
                time.sleep(0.05)
            self._outbox.put(None)
            try:
                self._ws.close()
            except Exception:
                pass
        self._closed.set()
        if self._server is not None:
            self._server.shutdown()


class MemoryTransport(Transport):
    """One end of an in-process pair (`memory_pair()`): what one end sends, the other receives."""

    def __init__(self):
        self._inbox = queue.Queue()
        self.peer = None
        self._connected = threading.Event()

    def start(self, on_message, on_close):
        def run():
            while True:
                msg = self._inbox.get()
                if msg is None:
                    on_close()
                    return
                on_message(msg if isinstance(msg, bytes) else json.loads(msg))

        self._connected.set()
        threading.Thread(target=run, name="memory-transport", daemon=True).start()

    def send(self, message):
        raw = bytes(message) if isinstance(message, (bytes, bytearray, memoryview)) else _dumps(message)
        self.peer._inbox.put(raw)   # serialized, as on a real wire

    def wait_connected(self, timeout=None):
        return self._connected.wait(timeout)

    def close(self):
        self.peer._inbox.put(None)
        self._inbox.put(None)


def memory_pair():
    a, b = MemoryTransport(), MemoryTransport()
    a.peer, b.peer = b, a
    return a, b


def open_transport(url, server=False, **options):
    """The transport for `url`, by scheme: ws:// and wss:// for now."""
    scheme = urlsplit(url).scheme
    if scheme in ("ws", "wss"):
        return WebSocketTransport(url, server=server, **options)
    raise ValueError("no transport for %r (supported: ws://, wss://)" % url)
