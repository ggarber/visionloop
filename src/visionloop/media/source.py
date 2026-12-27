"""Turns an incoming media stream into MediaSegments pushed into a graph."""

import logging
import os
import shutil
import tempfile
import time

from ..data import BATCH, REALTIME, MediaSegment
from . import frames
from .segmenter import Chunker, time_windows

log = logging.getLogger(__name__)


class StreamSource:
    """Feed it the bytes of a fragmented MP4 as they arrive (`feed`), then `end(path)` with the
    complete file. Each window becomes a standalone file in a temporary directory, pushed into
    `graph` as a MediaSegment as soon as it is complete. A regular (non-fragmented) mp4
    can't be cut while it arrives: `end` cuts it by time instead. It isn't a node, but it belongs
    to the graph: graph.close() (or cancel()) removes its temporary directory.

    `buffered_s`: seconds at the start of the stream that were recorded earlier ("batch"; None:
    everything). Batch windows are `batch_s` long, live ("realtime") ones `realtime_s`.
    `overlap_s`: seconds from the previous window to prepend to each window after the first."""

    def __init__(
        self,
        graph,
        buffered_s=None,
        batch_s=10.0,
        realtime_s=4.0,
        min_s=1.0,
        workdir=None,
        name="stream",
        clock=time.monotonic,
        overlap_s=0.0,
    ):
        self.graph = graph
        self.buffered_s = buffered_s
        self.lengths = {BATCH: batch_s, REALTIME: realtime_s}
        self.min_s = min_s
        self.overlap_s = max(0.0, float(overlap_s or 0.0))
        self.name = name
        self.clock = clock
        self.dir = tempfile.mkdtemp(prefix=name + "-", dir=workdir)
        graph.on_close(self._release)  # graph.close() / cancel() removes the windows' folder
        self.chunker = Chunker(buffered_s, self._on_window, clock, self.lengths, overlap_s=self.overlap_s)

    @property
    def fragmented(self):
        return self.chunker.windows > 0

    def feed(self, data):
        """Cheap enough to call on an event loop: parsing only, plus one small file write per window."""
        try:
            self.chunker.feed(data)
        except Exception:  # a parser bug must not lose the stream: fall back to cutting by time
            log.exception("[%s] segmenter failed; the rest is cut after the upload", self.name)
            self.chunker.enabled = False

    def _on_window(self, w):
        path = os.path.join(self.dir, "%04d.mp4" % w.index)
        with open(path, "wb") as f:
            f.write(w.data)
        log.info(
            "[%s] window %d (%s %.1f-%s s, %d fragments) queued",
            self.name,
            w.index,
            w.mode,
            w.start_s,
            "?" if w.end_s is None else "%.1f" % w.end_s,
            w.fragments,
        )
        self.graph.push(
            source=self,
            data=MediaSegment(
                w.index,
                w.mode,
                w.start_s,
                w.end_s,
                path=path,
                fragments=w.fragments,
                closed_at=w.closed_at,
                trim_s=w.trim_s,
            ),
        )

    def end(self, path):
        """The stream ended; `path` is the complete file. Raises DecodeError if it isn't a
        fragmented MP4 and can't be read either. The graph's end() / close() come after."""
        self.chunker.close()
        if self.fragmented:
            return
        for w in time_windows(
            frames.duration(path), self.buffered_s, self.lengths, self.min_s, overlap_s=self.overlap_s
        ):
            self.graph.push(
                source=self,
                data=MediaSegment(w.index, w.mode, w.start_s, w.end_s, path=path, cut=True, closed_at=self.clock()),
            )

    def _release(self):
        shutil.rmtree(self.dir, ignore_errors=True)
