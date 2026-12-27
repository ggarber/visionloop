# Utilities

`visionloop.utils` holds small helpers any node can use.

## Throttles

A throttle decides whether a piece of work may start now or should be skipped. The [VisionNode](vision.md#skipping-while-busy) uses one to skip a segment while it is still describing the previous one; a node of your own can use one the same way.

Every throttle has the same three parts:

| | does |
|---|---|
| `acquire(key=None) -> bool` | `True`: start the work, and call `release()` once it's done. `False`: skip it. `key` names the work (e.g. the segment), for messages |
| `release()` | the work `acquire` accepted has finished (it may finish on another thread) |
| `blocked_by` | the key of the work that made the last `acquire` return `False`, for a log message |

They are thread-safe, and count their refusals in `skipped`.

| throttle | lets work start |
|---|---|
| `SkipIfBusy()` | when nothing is running: one piece of work at a time. `busy` says whether one is running, `current` is its key |
| `MinInterval(seconds, clock=time.monotonic)` | at most once every `seconds`, counted from when the last accepted work started (`release()` does nothing) |
| `EveryN(n)` | 1 piece of work every `n` calls (the 1st, `(n+1)`th, ...); skips the `n - 1` calls in between |
| `Throttle()` | always: the base class. Subclass it for a rule of your own |

```python
from visionloop.utils import SkipIfBusy

throttle = SkipIfBusy()

async def on_detection(self, d):
    if not throttle.acquire(d.segment):
        log.warning("skipped %s: still busy with %s", d.segment.index, throttle.blocked_by.index)
        return
    self.track(self.work(d))              # in the background; End waits for it

async def work(self, d):
    try:
        ...                               # the slow part
    finally:
        throttle.release()
```

`MinInterval` reads naturally for work that runs inline: the `adaptive_vision` example plans on a detection at most every 10 s.

```python
from visionloop.utils import MinInterval

self.throttle = MinInterval(10)

async def on_detection(self, d):
    if d.detected and self.throttle.acquire(d.segment):
        await self.agent.respond()
```

The docstrings are in the [API reference](api.md).
