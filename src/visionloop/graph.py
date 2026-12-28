"""Nodes and the graph that connects them over pub/sub.

A node subscribes to data types and publishes data objects. The graph has one dispatch thread,
which runs an asyncio event loop: everything pushed into it from outside is queued and handled
there, one item at a time, in order. The next queued item only starts once every handler of the
current one (and everything they published) has finished, so handlers never run concurrently and
nodes need no locks.

Handlers can be plain functions or `async def` coroutines; the graph awaits coroutines. Either
way, the subscribers of an item run one after the other, in the order the nodes were added (the
order of the `subscribe` calls), depth first.

`publish(item)` from inside a handler returns an awaitable. The ordering guarantees:

- `await self.publish(item)` (in an async handler) dispatches `item` to all its subscribers right
  then: the await returns once they have all finished.
- Not awaited (a sync handler, or fire-and-forget), `item` is dispatched as soon as the handler
  returns (a coroutine: once it has finished), before the next subscriber of the item that
  handler was given, and before the handler is reported as done.
- The items one handler publishes are always dispatched in the order it published them: awaiting
  one first dispatches the earlier ones it didn't await.
- A handler that raises still gets what it published dispatched; then the `Error`.

So a sync handler that publishes once, at its end, behaves exactly as a direct call would. One
that publishes and then keeps working (e.g. a loop that publishes as it goes) has its items
delivered after it returns: make it `async def` and await `publish` if subscribers must see them
right away (the AgentNode's tool loop does).

`publish` from another thread, or on the loop outside a handler (e.g. from a task a handler
started that outlives it), queues the item like `push`.

Background work: a handler that must not hold up the graph (e.g. the VisionNode's description,
seconds of model time) starts it with `node.track(coroutine)` (Graph.track) and returns. The
coroutine runs as a task on the graph's loop while the next items are handled; what it publishes
is queued like `push`, and if it raises, an `Error` is published. The guarantee: `End` waits for
tracked work. When End's turn comes, the graph first waits for every tracked task (and the ones
they start) and handles what they published, then publishes End, so the AgentNode's answer sees
the last description. `cancel()` cancels the tracked tasks instead.

Because of that order, put observers and nodes that must see an item first earlier in the list:
e.g. a node that records a detection before a slower node describes it.

Blocking work (ffmpeg, model inference) can run synchronously inside handlers: nothing else runs
on the graph's loop. A handler may also await `asyncio.to_thread(...)`; the graph still waits
for it before moving on (`MediaSegment.decode` does this).

A handler that raises doesn't stop the graph: an `Error` is published instead.

Preparing: Graph(nodes) calls every node's `setup()` (subscriptions), then, unless
Graph(..., prepare=False), every node's `prepare()`: nodes that run models locally download and
load them then (DetectionNode: its detector's `prepare()`; VisionNode and
AgentNode: their model's, and the AgentNode's memory's). So building a graph can take a while the
first time (a download, then loading), and it is logged; a model that is already prepared costs
nothing. With prepare=False everything stays lazy: each model loads on its first use.

Lifecycle: Begin -> items -> End -> close(). The graph publishes `Begin` once, right before the first
item it handles (so subscribers added after Graph(...) see it). `end()` publishes `End` once,
after everything queued so far (and after the tracked background work, see above), and waits for
it; the graph keeps handling later items. `close()` ends the stream if it wasn't, waits, then releases: the
on_close callbacks and every node's `close()`, in reverse node order, so nothing the graph
created is left on disk. `cancel()` drops what's queued and releases too. Only the graph
publishes Begin and End: pushing or publishing them raises TypeError.

Tracing: with the TRACE environment variable set (1, true or yes; VISIONLOOP_TRACE works too), or
Graph(trace=True), every item published or pushed is logged with who produced it, and every node
that handles it is logged with how long it took (for a coroutine, until it finished; in both
cases including the items it published). Logger "visionloop.trace", level INFO.
"""

import asyncio
import contextvars
import inspect
import logging
import os
import threading
import time

from .data import Begin, End, Error, Event, MediaSegment

log = logging.getLogger(__name__)
trace_log = logging.getLogger("visionloop.trace")


def trace_enabled():
    """TRACE (or VISIONLOOP_TRACE) is set to 1, true or yes."""
    value = os.environ.get("TRACE") or os.environ.get("VISIONLOOP_TRACE") or ""
    return value.strip().lower() in ("1", "true", "yes", "on")


def _ensure_trace_output():
    """Tracing must show even when the app configured no logging."""
    if not logging.getLogger().handlers and not trace_log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        trace_log.addHandler(handler)
        trace_log.propagate = False
    trace_log.setLevel(logging.INFO)


def describe(data):
    """A short one-line description of a data item, for traces."""
    kind = type(data).__name__
    seg = _segment_of(data)
    parts = ["#%d" % seg.index] if seg is not None else []
    for attr in ("name", "label", "line", "text"):
        value = getattr(data, attr, None)
        if isinstance(value, str) and value:
            parts.append("%s=%r" % (attr, value[:80]))
            break
    short = getattr(data, "short", None)
    if callable(short):
        try:
            parts.append(short())
        except Exception:
            pass
    return "%s%s" % (kind, (" " + " ".join(parts)) if parts else "")


_STOP = object()


class _Mark:
    """A point in the queue end() waits for."""

    def __init__(self):
        self.event = threading.Event()


# The handler call running right now on a graph's loop (a _Frame), so publish() knows where it is.
_current = contextvars.ContextVar("visionloop_handler", default=None)


class _Frame:
    """One handler call: what it published and hasn't been dispatched yet, in order."""

    def __init__(self, graph):
        self.graph = graph
        self.pending = []
        self.closed = False

    async def flush(self, upto=None):
        """Dispatches the pending items in order, up to and including `upto` (None: all)."""
        while self.pending:
            p = self.pending.pop(0)
            await p._dispatch()
            if p is upto:
                return


class _Publish:
    """What publish() returns inside a handler. Awaiting it dispatches the item right away (the
    handler's earlier un-awaited items first); left alone, it's dispatched when the handler returns."""

    def __init__(self, graph, data, source, frame):
        self.graph, self.data, self.source, self.frame = graph, data, source, frame
        self.done = False

    async def _dispatch(self):
        if not self.done:
            self.done = True
            await self.graph._dispatch(self.data, self.source)

    async def _await(self):
        if self.done:
            return
        if self in self.frame.pending:
            await self.frame.flush(upto=self)
        else:
            await self._dispatch()

    def __await__(self):
        return self._await().__await__()


class _FromTask:
    """An item a tracked task published: queued, and handled before End (see Graph.track)."""

    def __init__(self, data):
        self.data = data


# Set inside a tracked task: the graph whose End waits for it.
_tracked = contextvars.ContextVar("visionloop_tracked", default=None)


class _Queued:
    """publish() outside a handler: the item was queued; there's nothing to wait for."""

    def __await__(self):
        return iter(())


_QUEUED = _Queued()


class Node:
    """Subclasses subscribe in `setup()` with `self.subscribe(Type, handler)`. A handler is a plain
    function or an `async def` coroutine function."""

    name = None
    enabled = True

    def attach(self, graph):
        self.graph = graph
        self.name = self.name or type(self).__name__
        self.setup()

    def setup(self):
        pass

    def prepare(self):
        """Downloads and loads what the node needs (models), so the first item doesn't wait for it.
        Called by Graph(...) after every node's setup(), unless Graph(..., prepare=False). The
        built-in nodes call their models' `prepare()` (idempotent: a shared model is loaded once).
        No-op by default."""

    def track(self, coro, data=None):
        """Runs `coro` in the background on the graph's loop: see Graph.track."""
        return self.graph.track(coro, node=self, data=data)

    def subscribe(self, data_type, handler):
        self.graph.subscribe(data_type, handler, self)

    def publish(self, data):
        """Publishes `data` and returns an awaitable: see Graph.publish."""
        return self.graph.publish(data, source=self)

    def flush(self):
        """Flushes any buffered work before End settles. Called by Graph before End waits for
        tracked tasks. No-op by default."""

    def close(self):
        """Releases what the node holds (processes, connections, temporary files). Called once by
        Graph.close() / Graph.cancel(), on the graph's thread, after the last item was handled.
        It must not publish. Keep the results the app reads after close (e.g. stats). No-op by
        default."""


def prepare(*things):
    """Calls `prepare()` on each of `things` that has one (models, detectors, memories; None and
    duck-typed objects without it are skipped). What the built-in nodes' prepare() uses."""
    for thing in things:
        fn = getattr(thing, "prepare", None)
        if callable(fn):
            fn()


def _segment_of(data):
    if isinstance(data, MediaSegment):
        return data
    return getattr(data, "segment", None)


def _who(source, default):
    if source is None:
        return default
    if isinstance(source, str):
        return source
    return getattr(source, "name", None) or type(source).__name__


class Graph:
    def __init__(self, nodes, name="graph", trace=None, prepare=True):
        """`nodes` are attached in order (their `setup()`), then, with `prepare` (the default),
        prepared (their `prepare()`: models are downloaded and loaded now; a failure raises here).
        prepare=False leaves every model to load on its first use. `trace`: see Tracing above."""
        self.name = name
        self.trace = trace_enabled() if trace is None else trace
        if self.trace:
            _ensure_trace_output()
        self.nodes = list(nodes)
        self._subs = []  # (type, handler, node), in subscription order
        self._loop = asyncio.new_event_loop()
        self._queue = asyncio.Queue()
        self._cancelled = False
        self._stopped = False
        self._ended = False
        self._released = False
        self._lifecycle = threading.Lock()
        self._on_close = []  # callables released with the nodes (see on_close)
        self._tasks = set()  # tracked background tasks (see track)
        self.begin = Begin(name, time.time(), source=self)
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        for node in self.nodes:
            node.attach(self)
        if prepare:
            try:
                self.prepare()
            except BaseException:
                self._loop.close()
                raise
        self._thread.start()

    def prepare(self):
        """Calls every node's `prepare()`, in node order, and logs the ones that took time.
        Graph(...) does it unless prepare=False; calling it again costs (almost) nothing."""
        started = time.monotonic()
        for node in self.nodes:
            t0 = time.monotonic()
            node.prepare()
            seconds = time.monotonic() - t0
            if seconds >= 0.05:
                log.info("[%s] prepared %s in %.1f s", self.name, node.name, seconds)
        seconds = time.monotonic() - started
        if seconds >= 0.05:
            log.info("[%s] prepared in %.1f s", self.name, seconds)

    def subscribe(self, data_type, handler, node=None):
        """`handler(item)` is a function or a coroutine function."""
        self._subs.append((data_type, handler, node))

    @property
    def ended(self):
        """True once end() or close() queued End (or cancel() stopped the graph)."""
        return self._ended or self._stopped

    @property
    def closed(self):
        """True once close() or cancel() was called."""
        return self._stopped

    def on_close(self, fn):
        """Registers `fn()` to be called when the graph releases its nodes (close() or cancel()),
        for things that aren't nodes but belong to the graph (e.g. a StreamSource's folder). They
        are released before the nodes, the last registered first."""
        self._on_close.append(fn)

    @staticmethod
    def _check(data, source):
        if not isinstance(data, Event):
            raise TypeError(
                "%s isn't an Event: graphs only carry Events (make it a dataclass that inherits "
                "from visionloop.Event)" % type(data).__name__
            )
        if isinstance(data, (Begin, End)):
            raise TypeError(
                "%s is published by the Graph only: use graph.end() to end the stream" % type(data).__name__
            )
        if data.source is None and source is not None and not isinstance(source, str):
            data.source = source

    def push(self, data, source=None):
        """Hands an item to the graph from any thread. It's handled on the graph's thread, after
        everything queued before it. `source` (who pushed it) becomes `data.source` unless that is
        set already. Only Events can be pushed, and not Begin or End (TypeError)."""
        self._check(data, source)
        if self.trace:
            trace_log.info("[%s] push %s (from %s)", self.name, describe(data), _who(data.source, "outside"))
        self._enqueue(data)

    def _enqueue(self, data):
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, data)
        except RuntimeError:  # the loop is closed: the graph has stopped
            log.debug("[%s] %s pushed after the graph stopped: dropped", self.name, type(data).__name__)

    def publish(self, data, source=None):
        """From a handler of this graph: returns an awaitable. Awaiting it dispatches `data` to its
        subscribers right away; if it isn't awaited, `data` is dispatched once the handler returns
        (see the module docstring for the exact order). Anywhere else, `data` is queued like push().
        `source` becomes `data.source` unless that is set already (Node.publish passes the node).
        Only Events can be published, and not Begin or End (TypeError)."""
        self._check(data, source)
        on_loop = threading.current_thread() is self._thread
        frame = _current.get() if on_loop else None
        if frame is None or frame.graph is not self or frame.closed:
            if on_loop and _tracked.get() is self:
                # From a tracked task: queued, and handled before End.
                if self.trace:
                    trace_log.info(
                        "[%s] push %s (from %s, in the background)",
                        self.name,
                        describe(data),
                        _who(data.source, "a task"),
                    )
                self._enqueue(_FromTask(data))
            else:
                self.push(data, source)
            return _QUEUED
        p = _Publish(self, data, source, frame)
        frame.pending.append(p)
        return p

    def track(self, coro, node=None, data=None):
        """Runs the coroutine `coro` as a background task on the graph's loop, while the graph goes
        on with the next items. Call it from a handler (on the graph's thread).

        - What the task publishes is queued like `push` (it runs outside any handler).
        - If it raises, the error is logged and an `Error` is published, as for a handler: `node`
          names who failed and `data` is what it was working on (its segment goes in the Error).
        - `End` waits for it: when End's turn comes, the graph waits for every tracked task (and
          those they start), handles what they published, and only then publishes End.
        - `cancel()` cancels the tracked tasks; `close()` ends the stream first, so it waits for them.

        Returns the asyncio.Task."""
        if threading.current_thread() is not self._thread:
            if inspect.iscoroutine(coro):
                coro.close()
            raise RuntimeError("graph.track() must be called on the graph's thread (from a handler)")
        task = self._loop.create_task(self._run_tracked(coro, node, data))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _run_tracked(self, coro, node, data):
        _current.set(None)  # not a handler: what it publishes is queued
        _tracked.set(self)
        name = _who(node, "task")
        started = time.monotonic()
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if self.trace:
                trace_log.info(
                    "[%s]   %s's background task failed after %.1f ms: %s",
                    self.name,
                    name,
                    (time.monotonic() - started) * 1000,
                    e,
                )
            log.error("[%s] %s failed in the background", self.name, name, exc_info=e)
            self._enqueue(_FromTask(Error(name, data, e, _segment_of(data), source=self)))
        else:
            if self.trace:
                trace_log.info(
                    "[%s]   %s's background task done (%.1f ms)", self.name, name, (time.monotonic() - started) * 1000
                )

    async def _flush(self):
        for node in self.nodes:
            result = node.flush()
            if inspect.isawaitable(result):
                await result

    async def _settle(self):
        """Before End: waits for the tracked tasks and handles what they published, until none is left."""
        while True:
            if self._tasks:
                if self.trace:
                    trace_log.info("[%s] End waits for %d background task(s)", self.name, len(self._tasks))
                await asyncio.wait(list(self._tasks))
            # Take what the tasks queued; leave everything else in place, in order.
            items = []
            while not self._queue.empty():
                items.append(self._queue.get_nowait())
            mine = [i.data for i in items if isinstance(i, _FromTask)]
            for i in items:
                if not isinstance(i, _FromTask):
                    self._queue.put_nowait(i)
            if not mine and not self._tasks:
                return
            for data in mine:
                if not self._cancelled:
                    await self._dispatch(data, "background")

    async def _cancel_tasks(self):
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _dispatch(self, data, source):
        """Calls every subscriber of `data`, one after the other, in subscription order, except the
        node that published it (`data.source`): a node never receives its own events."""
        if self.trace:
            trace_log.info("[%s] publish %s (by %s)", self.name, describe(data), _who(source, "the graph"))
        for data_type, handler, node in list(self._subs):
            if not isinstance(data, data_type) or (node is not None and data.source is node):
                continue
            name = node.name if node else getattr(handler, "__qualname__", "handler")
            started = time.monotonic()
            frame = _Frame(self)
            token = _current.set(frame)
            error = None
            try:
                result = handler(data)
                if inspect.isawaitable(result):
                    await result
            except Exception as e:
                error = e
            finally:
                _current.reset(token)
            frame.closed = True
            await frame.flush()  # what the handler published and didn't await, in order
            if error is not None:
                if self.trace:
                    trace_log.info(
                        "[%s]   %s failed on %s after %.1f ms: %s",
                        self.name,
                        name,
                        type(data).__name__,
                        (time.monotonic() - started) * 1000,
                        error,
                    )
                log.error("[%s] %s failed on %s", self.name, name, type(data).__name__, exc_info=error)
                if not isinstance(data, Error):
                    await self._dispatch(Error(name, data, error, _segment_of(data), source=self), None)
            elif self.trace:
                trace_log.info(
                    "[%s]   %s handled %s (%.1f ms)",
                    self.name,
                    name,
                    type(data).__name__,
                    (time.monotonic() - started) * 1000,
                )

    async def _main(self):
        began = False
        while True:
            data = await self._queue.get()
            if data is _STOP:
                if not self._cancelled:
                    await self._settle()  # close() waits for the tracked background work too
                return
            if isinstance(data, _Mark):
                if not self._cancelled:
                    await self._settle()  # so does end(), also when End was published before
                data.event.set()
            elif not self._cancelled:
                if isinstance(data, _FromTask):
                    data = data.data
                elif isinstance(data, End):
                    await self._flush()
                    await self._settle()  # End waits for the tracked background work
                    if self._cancelled:
                        continue
                if not began:
                    # Begin goes right before the first item (End included), not when the graph is
                    # built: subscribers added after Graph(...) and before the first push see it.
                    began = True
                    await self._dispatch(self.begin, "the graph")
                await self._dispatch(data, "the graph" if isinstance(data, End) else "queue")

    def _run(self):
        asyncio.set_event_loop(self._loop)
        try:
            try:
                self._loop.run_until_complete(self._main())
            finally:
                try:
                    self._loop.run_until_complete(self._cancel_tasks())
                finally:
                    self._release()
        finally:
            try:
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
                self._loop.run_until_complete(self._loop.shutdown_default_executor())
            finally:
                self._loop.close()

    def _release(self):
        """Calls the on_close callbacks (last registered first), then every node's close() in
        reverse node order. A failure is logged and the others still run."""
        if self._released:
            return
        self._released = True
        for fn in reversed(self._on_close):
            try:
                fn()
            except Exception:
                log.exception("[%s] on_close %r failed", self.name, fn)
        for node in reversed(self.nodes):
            try:
                node.close()
            except Exception:
                log.exception("[%s] %s.close() failed", self.name, node.name)

    def _queue_end(self):
        """Queues End once, after everything queued so far (call with _lifecycle held)."""
        if not self._ended and not self._stopped:
            self._ended = True
            if self.trace:
                trace_log.info("[%s] push End (from the graph)", self.name)
            self._enqueue(End(self.name, source=self))

    def end(self, timeout=None):
        """Ends the stream: publishes End (once) after everything queued so far and after the
        tracked background work (see track), and waits until it, and everything before it, has
        been handled. Called again, it waits for what was queued and tracked since. Nothing is released: the graph keeps
        handling what is pushed after (e.g. a peer's answer arriving over a TransportNode) until
        close(). Returns True if it finished within `timeout`."""
        if threading.current_thread() is self._thread:
            raise RuntimeError("graph.end() can't be called from one of its own handlers")
        with self._lifecycle:
            stopped = self._stopped
            if not stopped:
                self._queue_end()
                mark = _Mark()
                self._enqueue(mark)
        if stopped:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return mark.event.wait(timeout)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.cancel(wait=True)
        else:
            self.close()
        return False

    def close(self, timeout=None):
        """Ends the stream if end() wasn't called (End, after everything queued so far), waits
        until everything queued and the tracked background work have been handled, then releases
        the graph: the on_close callbacks and every node's close(), in reverse node order.
        Afterwards nothing the graph created is left on disk. Items pushed after close() are
        dropped. Calling it again does nothing."""
        if threading.current_thread() is self._thread:
            raise RuntimeError("graph.close() can't be called from one of its own handlers")
        with self._lifecycle:
            self._queue_end()
            self._stop()
        self._thread.join(timeout)

    def cancel(self, wait=False):
        """Drops the items still queued (the one being handled can't be interrupted; End is
        not published) and cancels the tracked background tasks (a model call already running in a
        thread finishes, but what it would publish is dropped), then releases the graph like
        close(). Returns at once unless `wait`: the release happens on the graph's thread once the
        running handler returns."""
        self._cancelled = True
        try:  # End may be waiting for them: don't let it
            self._loop.call_soon_threadsafe(lambda: [t.cancel() for t in list(self._tasks)])
        except RuntimeError:  # the loop is closed: the graph has stopped
            pass
        with self._lifecycle:
            self._stop()
        if wait and threading.current_thread() is not self._thread:
            self._thread.join()

    def _stop(self):
        if not self._stopped:
            self._stopped = True
            self._enqueue(_STOP)
