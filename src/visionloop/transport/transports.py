"""Transports: how TransportNodes exchange messages. A transport moves JSON-friendly dicts and
binary frames between peers; one side listens (server=True, accepting one or more peers), the other
connects.

  - WebSocketTransport  ws://host:port
  - MemoryTransport     two ends in one process, for tests (memory_pair())

Other transports (WebRTC data channels, MQTT, ...) implement the same four methods and are picked
by URL scheme in `open_transport`.
"""

import hmac
import inspect
import json
import logging
import queue
import threading
import time
from http import HTTPStatus
from urllib.parse import parse_qs, urlsplit, urlunsplit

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


def _accepts_peer(fn):
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return len(positional) >= 2 or any(p.kind == p.VAR_POSITIONAL for p in params)


def _is_media_or_end(raw):
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return True
    return isinstance(raw, str) and ('"type": "End"' in raw or '"type":"End"' in raw)


class _WebSocketPeer:
    def __init__(self, ws, event_outbox=None, media_outbox=None, send_cond=None):
        self.ws = ws
        self.event_outbox = event_outbox if event_outbox is not None else queue.Queue()
        self.media_outbox = media_outbox if media_outbox is not None else queue.Queue()
        self.send_cond = send_cond if send_cond is not None else threading.Condition()
        self.stop = threading.Event()
        self.pending = None

    def enqueue(self, raw):
        with self.send_cond:
            if _is_media_or_end(raw):
                self.media_outbox.put(bytes(raw) if isinstance(raw, (bytearray, memoryview)) else raw)
            else:
                self.event_outbox.put(raw)
            self.send_cond.notify()

    def has_pending(self):
        return not self.event_outbox.empty() or not self.media_outbox.empty() or self.pending is not None

    def wake(self):
        with self.send_cond:
            self.send_cond.notify_all()


def _extract_token(url, token=None):
    """Extracts an optional shared key from `token`, `?token=...`/`?key=...`, or URL password,
    and returns `(token, connect_url, safe_url)`."""
    parts = urlsplit(url)
    qs = parse_qs(parts.query, keep_blank_values=False)
    url_token = (qs.get("token") or qs.get("key") or [None])[0] or parts.password
    resolved = token if token is not None else url_token
    netloc = parts.hostname or ""
    if parts.port:
        netloc = "%s:%d" % (netloc, parts.port)
    clean_query = "&".join("%s=%s" % (k, v) for k, vals in qs.items() if k not in ("token", "key") for v in vals)
    connect_url = urlunsplit((parts.scheme, netloc, parts.path, clean_query, parts.fragment))
    safe_url = urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    return resolved, connect_url, safe_url


class WebSocketTransport(Transport):
    """WebSocket transport. `server=True` listens on the URL's host and port and accepts one or
    more clients; otherwise it connects to the URL, retrying for `connect_timeout_s` while the
    server starts.

    Authentication is disabled by default. Pass `token=...` or include `?token=...` / `?key=...`
    in the URL to require a shared key (`Authorization: Bearer <token>` or query parameter)."""

    def __init__(
        self,
        url,
        server=False,
        connect_timeout_s=30.0,
        max_message_bytes=64 * 1024 * 1024,
        reconnect=True,
        reconnect_delay_s=0.5,
        max_reconnect_delay_s=10.0,
        token=None,
    ):
        parts = urlsplit(url)
        if parts.scheme not in ("ws", "wss"):
            raise ValueError("WebSocketTransport needs a ws:// or wss:// URL, got %r" % url)
        self.url, self.server = url, server
        self.token, self._connect_url, self._safe_url = _extract_token(url, token)
        self.host, self.port = parts.hostname or "0.0.0.0", parts.port or (443 if parts.scheme == "wss" else 80)
        self.connect_timeout_s = connect_timeout_s
        self.max_message_bytes = max_message_bytes
        self.reconnect = reconnect
        self.reconnect_delay_s = reconnect_delay_s
        self.max_reconnect_delay_s = max_reconnect_delay_s
        self.on_connect = None
        self.on_disconnect = None
        self._server = None
        self._client_peer = None
        self._peers = []
        self._peers_lock = threading.Lock()
        self._pending = None
        self._ever_connected = False
        self._event_outbox = queue.Queue()
        self._media_outbox = queue.Queue()
        self._send_cond = threading.Condition()
        self._pre_connect_outbox = queue.Queue()
        self._connected = threading.Event()
        self._closed = threading.Event()

    @property
    def _ws(self):
        if self.server:
            with self._peers_lock:
                return self._peers[0].ws if self._peers else None
        return self._client_peer.ws if self._client_peer is not None else None

    def peers(self):
        if self.server:
            with self._peers_lock:
                return list(self._peers)
        return [self._client_peer] if self._client_peer is not None else []

    # -- connection -------------------------------------------------------------
    def start(self, on_message, on_close):
        self._on_message, self._on_close = on_message, on_close
        self._msg_accepts_peer = _accepts_peer(on_message)
        target = self._serve if self.server else self._connect
        threading.Thread(target=target, name="ws-transport", daemon=True).start()

    def _serve(self):
        from websockets.sync.server import serve

        def handler(ws):
            peer = _WebSocketPeer(ws)
            with self._peers_lock:
                if self._closed.is_set():
                    ws.close(1001, "closing")
                    return
                self._ever_connected = True
                while not self._pre_connect_outbox.empty():
                    try:
                        peer.enqueue(self._pre_connect_outbox.get_nowait())
                    except queue.Empty:
                        break
                self._peers.append(peer)
                self._connected.set()
            log.info("TransportNode connected: %s", self._safe_url)
            threading.Thread(target=self._send_loop, args=(peer,), name="ws-transport-send", daemon=True).start()
            if self.on_connect is not None:
                try:
                    self.on_connect(peer)
                except Exception:
                    log.exception("on_connect failed")
            try:
                self._receive(ws, peer)
            finally:
                with self._peers_lock:
                    if peer in self._peers:
                        self._peers.remove(peer)
                    if not self._peers:
                        self._connected.clear()
                peer.stop.set()
                peer.wake()
                if self.on_disconnect is not None:
                    try:
                        self.on_disconnect(peer)
                    except Exception:
                        log.exception("on_disconnect failed")
                if self._closed.is_set():
                    self._finish()

        def process_request(connection, request):
            if self.token is None:
                return None
            auth = request.headers.get("Authorization", "")
            provided = auth[7:].strip() if auth.lower().startswith("bearer ") else None
            if provided is None:
                qs = parse_qs(urlsplit(request.path).query, keep_blank_values=False)
                provided = (qs.get("token") or qs.get("key") or [None])[0]
            if not provided or not hmac.compare_digest(provided, self.token):
                return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
            return None

        with serve(
            handler,
            self.host,
            self.port,
            max_size=self.max_message_bytes,
            process_request=process_request if self.token is not None else None,
        ) as server:
            self._server = server
            log.info("TransportNode listening on ws://%s:%d", self.host, self.port)
            server.serve_forever()

    def _connect(self):
        from websockets.exceptions import InvalidStatus
        from websockets.sync.client import connect

        headers = {"Authorization": "Bearer %s" % self.token} if self.token is not None else None
        delay = self.reconnect_delay_s
        deadline = time.monotonic() + self.connect_timeout_s
        while not self._closed.is_set():
            try:
                with connect(
                    self._connect_url,
                    max_size=self.max_message_bytes,
                    open_timeout=5,
                    additional_headers=headers,
                ) as ws:
                    self._ever_connected = True
                    delay = self.reconnect_delay_s
                    peer = self._attach_client(ws)
                    self._receive(ws, peer)
                self._detach_client()
                if self._closed.is_set() or not self.reconnect:
                    self._finish()
                    return
                log.warning("TransportNode disconnected from %s; reconnecting in %.1fs", self._safe_url, delay)
            except InvalidStatus as e:
                self._detach_client()
                if e.response.status_code in (401, 403):
                    log.warning("Authentication failed for %s (%s)", self._safe_url, e.response.status_code)
                    self._finish()
                    return
                if self._closed.is_set():
                    return
            except OSError as e:
                self._detach_client()
                if self._closed.is_set():
                    return
                if not self._ever_connected and time.monotonic() > deadline:
                    log.warning("Could not connect to %s: %s", self._safe_url, e)
                    self._finish()
                    return
                if self._ever_connected and not self.reconnect:
                    self._finish()
                    return
                if self._ever_connected:
                    log.warning("TransportNode reconnect to %s failed: %s; retrying in %.1fs", self._safe_url, e, delay)
            self._closed.wait(delay)
            if self._ever_connected:
                delay = min(self.max_reconnect_delay_s, delay * 2)

    def _attach_client(self, ws):
        peer = _WebSocketPeer(
            ws, event_outbox=self._event_outbox, media_outbox=self._media_outbox, send_cond=self._send_cond
        )
        self._client_peer = peer
        self._connected.set()
        log.info("TransportNode connected: %s", self._safe_url)
        threading.Thread(target=self._send_loop, args=(peer,), name="ws-transport-send", daemon=True).start()
        if self.on_connect is not None:
            try:
                self.on_connect(peer)
            except Exception:
                log.exception("on_connect failed")
        return peer

    def _detach_client(self):
        peer = self._client_peer
        self._client_peer = None
        if peer is not None:
            peer.stop.set()
            peer.wake()
            if self.on_disconnect is not None:
                try:
                    self.on_disconnect(peer)
                except Exception:
                    log.exception("on_disconnect failed")

    def wait_connected(self, timeout=None):
        return self._connected.wait(timeout)

    # -- messages -----------------------------------------------------------------
    def _receive(self, ws, peer=None):
        from websockets.exceptions import ConnectionClosed

        try:
            for raw in ws:
                try:
                    msg = bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else json.loads(raw)
                    if self._msg_accepts_peer:
                        self._on_message(msg, peer)
                    else:
                        self._on_message(msg)
                except Exception:
                    log.exception("TransportNode: could not handle a message")
        except ConnectionClosed:
            pass

    def send(self, message, peer=None, exclude=None):
        raw = bytes(message) if isinstance(message, (bytes, bytearray, memoryview)) else _dumps(message)
        if not self.server:
            if exclude is not None and exclude is self._client_peer:
                return
            with self._send_cond:
                if _is_media_or_end(raw):
                    self._media_outbox.put(bytes(raw) if isinstance(raw, (bytearray, memoryview)) else raw)
                else:
                    self._event_outbox.put(raw)
                self._send_cond.notify()
            return
        if peer is not None:
            peer.enqueue(raw)
            return
        with self._peers_lock:
            targets = [p for p in self._peers if p is not exclude]
            if not targets and exclude is None and not self._ever_connected:
                self._pre_connect_outbox.put(raw)
                return
        for p in targets:
            p.enqueue(raw)

    def _send_loop(self, peer):
        from websockets.exceptions import ConnectionClosed

        ws, stop = peer.ws, peer.stop
        pending = self._pending if not self.server else peer.pending
        if pending is not None:
            try:
                ws.send(pending)
                if not self.server:
                    self._pending = None
                else:
                    peer.pending = None
            except (ConnectionClosed, OSError):
                return
        while not stop.is_set():
            raw = None
            with peer.send_cond:
                while not stop.is_set():
                    try:
                        raw = peer.event_outbox.get_nowait()
                        break
                    except queue.Empty:
                        pass
                    try:
                        raw = peer.media_outbox.get_nowait()
                        break
                    except queue.Empty:
                        pass
                    peer.send_cond.wait(timeout=0.05)
            if raw is None:
                if stop.is_set():
                    return
                continue
            try:
                ws.send(raw)
            except (ConnectionClosed, OSError):
                if not self.server:
                    self._pending = raw
                else:
                    peer.pending = raw
                return

    def _finish(self):
        if not self._closed.is_set():
            self._closed.set()
            self._on_close()

    def close(self, timeout=10.0):
        """Sends what is queued, then closes."""
        deadline = time.monotonic() + timeout
        if not self.server:
            if self._client_peer is not None:
                while (
                    (not self._event_outbox.empty() or not self._media_outbox.empty() or self._pending is not None)
                    and self._client_peer is not None
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.05)
            self._closed.set()
            if self._client_peer is not None:
                self._client_peer.stop.set()
            with self._send_cond:
                self._send_cond.notify_all()
            if self._client_peer is not None:
                try:
                    self._client_peer.ws.close()
                except Exception:
                    pass
            return

        while time.monotonic() < deadline:
            with self._peers_lock:
                peers = list(self._peers)
            if not peers or all(not p.has_pending() for p in peers):
                break
            time.sleep(0.05)
        self._closed.set()
        with self._peers_lock:
            peers = list(self._peers)
        for p in peers:
            p.stop.set()
            p.wake()
            try:
                p.ws.close()
            except Exception:
                pass
        if self._server is not None:
            self._server.shutdown()
        self._finish()


class MemoryTransport(Transport):
    """One end of an in-process pair (`memory_pair()`): what one end sends, the other receives."""

    def __init__(self):
        self._inbox = queue.Queue()
        self.peer = None
        self.on_connect = None
        self.on_disconnect = None
        self._connected = threading.Event()

    def peers(self):
        return [self.peer] if self._connected.is_set() and self.peer is not None else []

    def start(self, on_message, on_close):
        accepts_peer = _accepts_peer(on_message)

        def run():
            while True:
                msg = self._inbox.get()
                if msg is None:
                    if self.on_disconnect is not None:
                        self.on_disconnect(self.peer)
                    on_close()
                    return
                decoded = msg if isinstance(msg, bytes) else json.loads(msg)
                if accepts_peer:
                    on_message(decoded, self.peer)
                else:
                    on_message(decoded)

        self._connected.set()
        if self.on_connect is not None:
            self.on_connect(self.peer)
        threading.Thread(target=run, name="memory-transport", daemon=True).start()

    def send(self, message, peer=None, exclude=None):
        if exclude is self.peer:
            return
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
