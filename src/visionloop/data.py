"""The events nodes pass to each other: dataclasses that inherit from Event. Apps define their own
types the same way (a dataclass subclass of Event) and publish them like the built-in ones."""

import asyncio
import dataclasses
import math
import time
from dataclasses import dataclass, field
from typing import Any

BATCH, REALTIME = "batch", "realtime"


def fmt_time(s):
    """Seconds as mm:ss."""
    s = max(0, int(math.floor(s + 0.5)))
    return "%02d:%02d" % (s // 60, s % 60)


@dataclass(eq=False)
class Event:
    """The base of everything that travels through a graph. The graph only accepts Events.

    `source` is who published it, for debugging and to avoid loops: the Node that published it
    (Node.publish), the object that pushed it (`graph.push(event, source=...)`: e.g. a
    StreamSource, or the TransportNode that received it from a peer), the Graph for what the graph
    publishes itself (Begin, End, Error), or None when the app pushed it without saying. It is set
    once, by the first publish or push, keyword-only, and kept out of repr, equality and the
    transport codec. A node never receives the events it published itself."""

    source: Any = field(default=None, kw_only=True, repr=False, compare=False)


@dataclass(eq=False)
class MediaSegment(Event):
    """A piece of the input video, analysed on its own.

    `path` is a standalone video file of just this segment (`cut=False`), or the whole video,
    from which `start_s`..`end_s` is cut when it's decoded (`cut=True`). `mode` is BATCH for
    recorded video and REALTIME for live video. `timings` collects each node's step times."""

    index: int
    mode: str
    start_s: float
    end_s: float | None = None  # None until known (the last segment of a stream)
    path: str = ""
    cut: bool = False
    fragments: int = 0
    closed_at: float = 0.0  # time.monotonic() when the segment was complete
    trim_s: float = 0.0  # leading seconds to skip when decoding an overlapping fragment
    timings: dict = field(default_factory=dict)
    frames: list = field(default_factory=list, repr=False, compare=False)
    times: list = field(default_factory=list, repr=False, compare=False)
    duration_s: float = field(default=0.0, repr=False, compare=False)
    fps: float = field(default=0.0, repr=False, compare=False)
    # decode() results by options: a MediaSegment once decoded, the asyncio.Task while it decodes
    _decoded: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def length_s(self):
        return None if self.end_s is None else self.end_s - self.start_s

    async def decode(self, fps=2.0, max_count=32, max_px=512):
        """Decode the segment into evenly spaced frames sampled at `fps` (fewer for long
        segments, at most `max_count`), longest edge at most `max_px`. Returns a `MediaSegment`
        with `frames`, `times`, `duration_s` and `fps` populated (this segment on the first decode,
        or a copy with those fields if decoded again with different options).

        ffmpeg runs in a worker thread (asyncio.to_thread), and the result is kept on the segment
        per set of options: every node that asks for the same options gets the same decoded
        segment, decoded once, and callers awaiting it at the same time share one decode. A failure
        (DecodeError, a ValueError) is kept too and raised to every caller.

        Each decode (once per set of options) records `queued_s` (from `closed_at` to its start)
        and `decode_s` in `timings`, and sets `end_s` if it wasn't known. The frames live as long
        as the segment does. The segment's file is left in place: whoever created it removes it
        and graph.close() releases it (StreamSource, MediaSource, TransportNode)."""
        key = (fps, max_count, max_px)
        cached = self._decoded.get(key)
        if isinstance(cached, MediaSegment):
            return cached
        if cached is None:
            cached = self._decoded[key] = asyncio.ensure_future(self._decode(key))
        if cached.done():
            seg = cached.result()  # raises a failed decode's error again
        else:
            seg = await asyncio.shield(cached)  # one caller being cancelled doesn't cancel the others' decode
        self._decoded[key] = seg
        return seg

    async def _decode(self, key):
        from .media import frames  # video imports this module

        fps, max_count, max_px = key
        opts = {"fps": fps, "max_count": max_count, "max_px": max_px}
        self.timings["queued_s"] = round(time.monotonic() - self.closed_at, 2)
        started = time.monotonic()
        if self.cut:
            decoded = await asyncio.to_thread(
                frames.extract, self.path, start=self.start_s, length=self.length_s, **opts
            )
        elif self.trim_s:
            decoded = await asyncio.to_thread(
                frames.extract, self.path, start=self.trim_s, length=self.length_s, **opts
            )
        else:
            decoded = await asyncio.to_thread(frames.extract, self.path, known_duration=self.length_s, **opts)
        self.timings["decode_s"] = round(time.monotonic() - started, 2)
        if self.end_s is None:
            self.end_s = round(self.start_s + decoded.duration_s, 3)
        if not self.frames:
            self.frames = decoded.frames
            self.times = decoded.times
            self.duration_s = decoded.duration_s
            self.fps = decoded.fps
            return self
        return dataclasses.replace(
            self,
            frames=decoded.frames,
            times=decoded.times,
            duration_s=decoded.duration_s,
            fps=decoded.fps,
            source=self.source,
        )


@dataclass(eq=False)
class ReleasedSegment(Event):
    """A segment a RingBuffer let through: the ones it had stored when something was detected
    (`segment.mode` BATCH), then the live ones (REALTIME) until nothing is detected for a while.
    It's its own type so a TransportNode can send just these and not every captured segment;
    the peer receives a plain MediaSegment."""

    segment: MediaSegment


@dataclass(eq=False)
class DetectionResult(Event):
    """What a detector found in a segment. `label_probabilities` has P(label) for every label it was
    asked about; `targets` are the labels that count; `detected` is P(any target) >= threshold.

    `segment` is the MediaSegment it was detected in (with decoded `frames`, `times`, `duration_s`
    and `fps`). A detector may leave it out: the DetectionNode always sets `segment` to the segment
    it decoded before publishing, so every published DetectionResult has its segment. Received over
    a transport, `segment` is rebuilt from its metadata (index, mode, start, end, timings), without
    the media or frames."""

    detected: bool
    probability: float
    label_probabilities: dict
    targets: list
    answers: dict  # the detector's raw output
    duration_s: float
    frame_times_s: list = field(default_factory=list)
    segment: MediaSegment = None  # always set once published (see above)
    detect_bounding_box: bool = True

    def to_dict(self):
        return {
            "detected": self.detected,
            "probability": self.probability,
            "label_probabilities": self.label_probabilities,
            "targets": self.targets,
            "answers": self.answers,
            "duration_s": self.duration_s,
            "frame_times_s": self.frame_times_s,
            "detect_bounding_box": self.detect_bounding_box,
        }

    @property
    def boxes(self):
        """Bounding boxes from `answers['boxes']` when `detect_bounding_box` is True, else []."""
        if not self.detect_bounding_box or not isinstance(self.answers, dict):
            return []
        return list(self.answers.get("boxes") or ())

    def _top(self):
        return sorted(
            ((p, label) for label, p in self.label_probabilities.items() if label in self.targets), reverse=True
        )

    def objects(self, min_p=0.05):
        """Target labels with P >= min_p, most likely first, as {label, confidence, box, tags}.
        `box` is the highest-confidence bounding box for that label when available and
        `detect_bounding_box` is True, else None; `tags` is []."""
        best_box = {}
        for entry in self.boxes:
            label = entry.get("label")
            if label is None or "box" not in entry:
                continue
            prev = best_box.get(label)
            if prev is None or entry.get("confidence", 0.0) > prev.get("confidence", 0.0):
                best_box[label] = entry
        return [
            {
                "label": label,
                "confidence": round(p, 4),
                "box": best_box[label]["box"] if label in best_box else None,
                "tags": [],
            }
            for p, label in self._top()
            if p >= min_p
        ]

    def short(self):
        """'person (p=0.93), box (p=0.10)' or 'nothing detected (p=0.08)'."""
        if not self.detected:
            return "nothing detected (p=%.2f)" % self.probability
        top = self._top()
        return ", ".join("%s (p=%.2f)" % (label, p) for p, label in top if p >= 0.05) or top[0][1]

    def summary(self):
        if not self.detected:
            return "None of %s detected (p=%.2f)." % (", ".join(self.targets), self.probability)
        return "Detected in a %.1fs clip: %s." % (self.duration_s, self.short())


@dataclass(eq=False)
class VisionResult(Event):
    """A model's description of a segment. `segment` is the MediaSegment described: the same object
    as `detection.segment`. The VisionNode always sets both. Over a transport, `segment` is
    rebuilt from its metadata, without the media."""

    text: str
    segment: MediaSegment = None  # always set once published
    detection: DetectionResult | None = None


@dataclass(eq=False)
class ContextUpdate(Event):
    """The AgentNode's context line for a segment (published again when the line changes)."""

    line: str
    segment: MediaSegment | None = None


@dataclass(eq=False)
class ToolRequest(Event):
    call_id: str
    name: str
    arguments: dict


@dataclass(eq=False)
class ToolResponse(Event):
    call_id: str
    name: str
    arguments: dict
    result: Any


@dataclass(eq=False)
class AgentResult(Event):
    """The AgentNode's answer once the stream ended: its final text and the tools it called."""

    text: str
    tool_calls: list  # [{name, arguments, result}]
    stats: dict = field(default_factory=dict)  # llm_s, tokens (per turn), tools_s


@dataclass(eq=False)
class Begin(Event):
    """The stream starts. Published by the Graph only, once, right before the first item it handles (nodes can set
    up per stream). `graph` is the graph's name; `started_at` the wall-clock time (time.time())."""

    graph: str = ""
    started_at: float = 0.0


@dataclass(eq=False)
class End(Event):
    """No more input. Published by the Graph only, once, from graph.end() (or graph.close() if the
    stream wasn't ended), after every item queued before it: the AgentNode answers, buffers
    release, nodes finish. A TransportNode can send it to the peer (`send=[..., End]`), where it
    sets `link.ended` instead of being published. `graph` is the name of the graph that ended."""

    graph: str = ""


@dataclass(eq=False)
class Error(Event):
    """A node's handler raised. `data` is what it was handling, `segment` the segment it was
    about (None for errors not tied to one, such as the AgentNode's answer)."""

    node: str
    data: Any
    exception: BaseException
    segment: MediaSegment | None = None

    @property
    def message(self):
        return "%s: %s" % (type(self.exception).__name__, self.exception)
