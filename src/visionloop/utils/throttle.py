"""Throttles: decide whether a piece of work may start now, or should be skipped.

Every throttle has the same three parts, so a node can take any of them:

- `acquire(key=None) -> bool`: True means go ahead (and call `release()` once the work is done);
  False means skip it. `key` names the work (e.g. the segment), for messages.
- `release()`: the work an `acquire` accepted has finished.
- `blocked_by`: the key of the work that made the last `acquire` return False (the one still
  running, or the last one accepted), for a log message.

    throttle = SkipIfBusy()
    if not throttle.acquire(seg):
        log.warning("skipped %s: still busy with %s", seg, throttle.blocked_by)
        return
    try:
        work(seg)
    finally:
        throttle.release()

All of them are thread-safe: the work can finish on another thread than the one that started it.
"""

import threading
import time


class Throttle:
    """The interface (see the module docstring). This base class lets everything through."""

    blocked_by = None

    def acquire(self, key=None):
        """True: start the work (then call release() when it's done). False: skip it."""
        return True

    def release(self):
        """The accepted work has finished."""


class SkipIfBusy(Throttle):
    """One piece of work at a time: while one is running (acquired and not released yet), new ones
    are skipped. `busy` says whether one is running and `current` is its key. The VisionNode uses
    it so a new segment isn't described while the previous description is still in progress."""

    def __init__(self):
        self._lock = threading.Lock()
        self._busy = False
        self.current = None
        self.blocked_by = None
        self.skipped = 0   # how many acquire() calls returned False

    @property
    def busy(self):
        return self._busy

    def acquire(self, key=None):
        with self._lock:
            if self._busy:
                self.blocked_by = self.current
                self.skipped += 1
                return False
            self._busy, self.current = True, key
            return True

    def release(self):
        with self._lock:
            self._busy, self.current = False, None

    def __repr__(self):
        return "SkipIfBusy(busy=%s)" % self._busy


class MinInterval(Throttle):
    """At most once every `seconds`: an acquire within `seconds` of the last accepted one is
    refused (`blocked_by` is that one's key). `release()` does nothing: the interval runs from when
    the work started. `clock` is a function returning seconds (default time.monotonic)."""

    def __init__(self, seconds, clock=time.monotonic):
        self.seconds = seconds
        self.clock = clock
        self._lock = threading.Lock()
        self._last = None
        self._last_key = None
        self.blocked_by = None
        self.skipped = 0

    def acquire(self, key=None):
        with self._lock:
            now = self.clock()
            if self._last is not None and now - self._last < self.seconds:
                self.blocked_by = self._last_key
                self.skipped += 1
                return False
            self._last, self._last_key = now, key
            return True

    def __repr__(self):
        return "MinInterval(%gs)" % self.seconds


class EveryN(Throttle):
    """Accepts 1 piece of work every `n` calls (the 1st, (n+1)th, ...); the `n - 1` calls in
    between are skipped (`blocked_by` is the last accepted key). `release()` does nothing."""

    def __init__(self, n):
        n = int(n)
        if n < 1:
            raise ValueError("EveryN requires n >= 1, got %r" % n)
        self.n = n
        self._lock = threading.Lock()
        self._count = 0
        self._last_key = None
        self.blocked_by = None
        self.skipped = 0

    def acquire(self, key=None):
        with self._lock:
            idx = self._count
            self._count += 1
            if idx % self.n != 0:
                self.blocked_by = self._last_key
                self.skipped += 1
                return False
            self._last_key = key
            return True

    def __repr__(self):
        return "EveryN(%d)" % self.n
