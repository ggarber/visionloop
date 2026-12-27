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

    def __init__(
        self,
        url,
        server=False,
        connect_timeout_s=30.0,
        max_message_bytes=64 * 1024 * 1024,
        reconnect=True,
        reconnect_delay_s=0.5,
        max_reconnect_delay_s=10.0,
    ):
        parts = urlsplit(url)
        if parts.scheme not in ("ws", "wss"):
            raise ValueError("WebSocketTransport needs a ws:// or wss:// URL, got %r" % url)
        self.url, self.server = url, server
        self.host, self.port = parts.hostname or "0.0.0.0", parts.port or (443 if parts.scheme == "wss" else 80)
        self.connect_timeout_s = connect_timeout_s
        self.max_message_bytes = max_message_bytes
        self.reconnect = reconnect
        self.reconnect_delay_s = reconnect_delay_s
        self.max_reconnect_delay_s = max_reconnect_delay_s
        self._ws = None
        self._server = None
        self._send_stop = None
        self._pending = None
        self._ever_connected = False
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
            if self._ws is not None:  # one active peer per transport
                ws.close(1013, "busy: this TransportNode already has a peer")
                return
            self._attach(ws)
            try:
                self._receive(ws)
            finally:
                self._detach()
                if self._closed.is_set() or not self.reconnect:
                    self._finish()

        with serve(handler, self.host, self.port, max_size=self.max_message_bytes) as server:
            self._server = server
            log.info("TransportNode listening on ws://%s:%d", self.host, self.port)
            server.serve_forever()

    def _connect(self):
        from websockets.sync.client import connect

        delay = self.reconnect_delay_s
        deadline = time.monotonic() + self.connect_timeout_s
        while not self._closed.is_set():
            try:
                with connect(self.url, max_size=self.max_message_bytes, open_timeout=5) as ws:
                    self._ever_connected = True
                    delay = self.reconnect_delay_s
                    self._attach(ws)
                    self._receive(ws)
                self._detach()
                if self._closed.is_set() or not self.reconnect:
                    self._finish()
                    return
                log.warning("TransportNode disconnected from %s; reconnecting in %.1fs", self.url, delay)
            except OSError as e:
                self._detach()
                if self._closed.is_set():
                    return
                if not self._ever_connected and time.monotonic() > deadline:
                    log.warning("Could not connect to %s: %s", self.url, e)
                    self._finish()
                    return
                if self._ever_connected and not self.reconnect:
                    self._finish()
                    return
                if self._ever_connected:
                    log.warning("TransportNode reconnect to %s failed: %s; retrying in %.1fs", self.url, e, delay)
            self._closed.wait(delay)
            if self._ever_connected:
                delay = min(self.max_reconnect_delay_s, delay * 2)

    def _attach(self, ws):
        self._ws = ws
        stop = threading.Event()
        self._send_stop = stop
        self._connected.set()
        log.info("TransportNode connected: %s", self.url)
        threading.Thread(target=self._send_loop, args=(ws, stop), name="ws-transport-send", daemon=True).start()

    def _detach(self):
        self._ws = None
        if self._send_stop is not None:
            self._send_stop.set()
            self._send_stop = None
        if self.server:
            self._connected.clear()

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

    def send(self, message):
        raw = bytes(message) if isinstance(message, (bytes, bytearray, memoryview)) else _dumps(message)
        self._outbox.put(raw)

    def _send_loop(self, ws, stop):
        from websockets.exceptions import ConnectionClosed

        if self._pending is not None:
            try:
                ws.send(self._pending)
                self._pending = None
            except (ConnectionClosed, OSError):
                return
        while not stop.is_set():
            try:
                raw = self._outbox.get(timeout=0.05)
            except queue.Empty:
                continue
            if raw is None:
                return
            try:
                ws.send(raw)
            except (ConnectionClosed, OSError):
                self._pending = raw
                return

    def _finish(self):
        if not self._closed.is_set():
            self._closed.set()
            self._on_close()

    def close(self, timeout=10.0):
        """Sends what is queued, then closes."""
        if self._ws is not None:
            deadline = time.monotonic() + timeout
            while (
                (not self._outbox.empty() or self._pending is not None)
                and self._ws is not None
                and time.monotonic() < deadline
            ):
                time.sleep(0.05)
        self._closed.set()
        if self._send_stop is not None:
            self._send_stop.set()
        self._outbox.put(None)
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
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
        self.peer._inbox.put(raw)  # serialized, as on a real wire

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
