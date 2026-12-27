"""Keeps the last seconds of video and lets them through once something is detected."""

import logging
import os
from collections import deque

from ..data import BATCH, REALTIME, DetectionResult, End, MediaSegment, ReleasedSegment
from ..graph import Node

log = logging.getLogger(__name__)


class RingBuffer(Node):
    """Holds the last `buffer_s` seconds of segments (before the newest one), and releases video only around detections.

    - While idle, every MediaSegment is stored; older ones drop out (their files are deleted).
    - When a `DetectionResult` with `detected=True` arrives (e.g. from a DetectionNode later in
      the graph), it publishes the stored segments as ReleasedSegment, oldest first, with mode
      BATCH; then the detected segment and every new one as it arrives, with mode REALTIME.
    - After `idle_s` seconds of video without a detection it stops and stores again (None: never
      stops once triggered).
    - `trigger=False` releases everything as it arrives (no detection needed).

    Put it before the detection node, so it stores a segment before that segment is detected.
    Released segments are their own type so that a TransportNode sends only those:
    `TransportNode(url, send=[ReleasedSegment, End])`. With `delete=True` a released
    segment's file is deleted once the next segment arrives (it has been sent by then)."""

    def __init__(self, buffer_s=8.0, idle_s=15.0, trigger=True, delete=True, name="ring"):
        self.buffer_s = buffer_s
        self.idle_s = idle_s
        self.trigger = trigger
        self.delete = delete
        self.name = name
        self.active = not trigger
        self.released = 0
        self._stored = deque()
        self._done = []  # released, deleted on the next segment
        self._last_detected = None  # end of the last segment with a detection (video time)
        self._released_ids = set()

    def setup(self):
        self.subscribe(MediaSegment, self.on_segment)
        self.subscribe(DetectionResult, self.on_detection)
        self.subscribe(End, self.on_end)

    @property
    def stored(self):
        """The segments held right now, oldest first."""
        return list(self._stored)

    def on_segment(self, seg):
        self._delete_done()
        if self.active:
            self._release(seg, REALTIME)
            return
        self._stored.append(seg)
        # keep `buffer_s` seconds before the newest segment (which may be the one detected next)
        while len(self._stored) > 1 and sum(s.length_s or 0.0 for s in list(self._stored)[:-1]) > self.buffer_s:
            self._drop(self._stored.popleft())

    def on_detection(self, d):
        seg = d.segment
        if not self.trigger or seg is None:
            return
        end = seg.end_s if seg.end_s is not None else seg.start_s
        if d.detected:
            self._last_detected = end
            if not self.active:
                self.active = True
                log.info(
                    "[%s] %s detected in #%d: releasing %d stored segments",
                    self.name,
                    d.short(),
                    seg.index,
                    len(self._stored),
                )
                stored = list(self._stored)
                self._stored.clear()
                for s in stored:
                    if s is not seg:
                        self._release(s, BATCH)
                self._release(seg, REALTIME)
        elif (
            self.active
            and self.idle_s is not None
            and self._last_detected is not None
            and end - self._last_detected >= self.idle_s
        ):
            self.active = False
            log.info("[%s] nothing detected for %.0f s: storing again", self.name, end - self._last_detected)

    def _release(self, seg, mode):
        if id(seg) in self._released_ids:
            return
        self._released_ids.add(id(seg))
        seg.mode = mode
        self.released += 1
        self.publish(ReleasedSegment(seg))
        self._done.append(seg)

    def _delete_done(self):
        done, self._done = self._done, []
        for seg in done:
            self._released_ids.discard(id(seg))
            if self.delete:
                self._remove(seg)

    def _drop(self, seg):
        self._remove(seg)

    def _remove(self, seg):
        if seg.path and not seg.cut and os.path.exists(seg.path):
            os.remove(seg.path)

    def on_end(self, _):
        self._delete_done()
        for seg in self._stored:
            self._remove(seg)
        self._stored.clear()

    def close(self):
        """Removes the files of the segments still held (also when the stream was cancelled)."""
        self.on_end(None)
