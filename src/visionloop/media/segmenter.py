"""Cut an incoming fragmented MP4 into windows while it is still arriving.

A stream is one fMP4: the init segment (ftyp+moov), then fragments (moof+mdat), first recorded
video and then live video. `buffered_s` says how many seconds of media were recorded earlier:
  - fragments that start before that point are "batch" and grouped into `batch_s` windows,
  - later ones are "realtime" and grouped into `realtime_s` windows.
Windows don't overlap unless `overlap_s > 0`, in which case each window after the first
includes up to `overlap_s` seconds from the previous one. A fragment's media time comes from
its video track's tfdt box, so the grouping follows the video itself, not when the bytes arrived.

Each window is handed over as init segment + its fragments: a small standalone fMP4 that ffmpeg
can decode on its own (every fragment starts on a keyframe).

A body that is not a fragmented MP4 (a regular mp4 upload) turns the chunker off; the caller then
cuts that file into windows by time once it is complete (see `time_windows`).
"""

import logging
import struct
from dataclasses import dataclass

from ..data import BATCH, REALTIME

log = logging.getLogger(__name__)

EPS = 0.05  # seconds of slack when comparing media times


@dataclass
class Window:
    index: int
    mode: str  # BATCH or REALTIME
    start_s: float  # media time from the start of the stream
    end_s: float = None  # None until known (the last window of a stream)
    data: bytes = b""  # standalone fMP4 (init + fragments); empty for time-based windows
    fragments: int = 0
    closed_at: float = 0.0  # time.monotonic() when the window was complete
    trim_s: float = 0.0  # leading seconds to skip when decoding an overlapping fragment

    @property
    def length_s(self):
        return None if self.end_s is None else self.end_s - self.start_s


def mode_at(t, buffered_s):
    return BATCH if buffered_s is None or t < buffered_s - EPS else REALTIME


def time_windows(duration_s, buffered_s, lengths, min_s=1.0, overlap_s=0.0):
    """Windows for a whole file of `duration_s` seconds: batch windows up to `buffered_s`
    (everything when None), realtime windows after it. `lengths` = {mode: seconds}. A tail
    shorter than `min_s` is merged into the window before it. With `overlap_s` > 0, each
    window after the first starts up to `overlap_s` seconds into the previous one."""
    overlap = max(0.0, float(overlap_s or 0.0))
    out = []
    t = 0.0
    while t < duration_s - EPS:
        mode = mode_at(t, buffered_s)
        end = t + lengths[mode]
        if mode == BATCH and buffered_s is not None:
            end = min(end, buffered_s)
        end = min(end, duration_s)
        start = round(max(0.0, t - overlap) if out else t, 3)
        if out and end - t < min_s and out[-1].mode == mode:
            out[-1].end_s = round(end, 3)
        else:
            out.append(Window(len(out), mode, start, round(end, 3)))
        t = end
    return out


# --------------------------------------------------------------------------
# MP4 box parsing (just enough for the video track's timescale and fragment start times)
# --------------------------------------------------------------------------
def _boxes(data, offset=0, end=None):
    """Yield (type, payload_start, box_end) for the boxes in data[offset:end]."""
    end = len(data) if end is None else end
    while offset + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, offset)
        header = 8
        if size == 1:
            if offset + 16 > end:
                return
            size = struct.unpack_from(">Q", data, offset + 8)[0]
            header = 16
        elif size == 0:
            size = end - offset
        if size < header or offset + size > end:
            return
        yield kind, offset + header, offset + size
        offset += size


def _child(data, start, end, kind):
    for k, s, e in _boxes(data, start, end):
        if k == kind:
            return s, e
    return None


def _video_track(moov):
    """(track_id, timescale) of the first video track in a moov box payload, or None."""
    for kind, s, e in _boxes(moov):
        if kind != b"trak":
            continue
        tkhd = _child(moov, s, e, b"tkhd")
        mdia = _child(moov, s, e, b"mdia")
        if not tkhd or not mdia:
            continue
        hdlr = _child(moov, mdia[0], mdia[1], b"hdlr")
        mdhd = _child(moov, mdia[0], mdia[1], b"mdhd")
        if not hdlr or not mdhd or moov[hdlr[0] + 8 : hdlr[0] + 12] != b"vide":
            continue
        v = moov[tkhd[0]]
        track_id = struct.unpack_from(">I", moov, tkhd[0] + (20 if v == 1 else 12))[0]
        v = moov[mdhd[0]]
        timescale = struct.unpack_from(">I", moov, mdhd[0] + (20 if v == 1 else 12))[0]
        return track_id, timescale
    return None


def _fragment_time(moof, track_id):
    """baseMediaDecodeTime of `track_id` in a moof box payload, or None."""
    for kind, s, e in _boxes(moof):
        if kind != b"traf":
            continue
        tfhd = _child(moof, s, e, b"tfhd")
        tfdt = _child(moof, s, e, b"tfdt")
        if not tfhd or not tfdt or struct.unpack_from(">I", moof, tfhd[0] + 4)[0] != track_id:
            continue
        if moof[tfdt[0]] == 1:
            return struct.unpack_from(">Q", moof, tfdt[0] + 4)[0]
        return struct.unpack_from(">I", moof, tfdt[0] + 4)[0]
    return None


class Chunker:
    """Feed it the request body piece by piece; it calls `on_window(window)` as each window
    is complete. Call `close()` when the body ends."""

    def __init__(self, buffered_s, on_window, clock, lengths, overlap_s=0.0):
        """`lengths` = {BATCH: seconds, REALTIME: seconds}. With `overlap_s` > 0, each window
        after the first includes up to `overlap_s` seconds of fragments from the previous window."""
        self.buffered_s = buffered_s
        self.lengths = lengths
        self.overlap_s = max(0.0, float(overlap_s or 0.0))
        self.on_window = on_window
        self.clock = clock  # time.monotonic, injectable for tests
        self.enabled = True  # False once the body turns out not to be a fragmented MP4
        self.windows = 0  # windows handed over so far
        self._buf = bytearray()
        self._init = b""
        self._moov_seen = False
        self._track = None  # (track_id, timescale)
        self._origin = None  # tfdt (seconds) of the first fragment
        self._moof = None  # moof waiting for its mdat
        self._moof_t = None
        self._last_t = None  # start of the previous fragment
        self._gap = None  # duration of the previous fragment, used as an estimate
        self._win = None  # open window: [mode, start_s, [(rel_s, data)]]
        self._history = []  # recent [(start_s, end_s, data)] for overlapping windows

    def _disable(self, why):
        if self.enabled:
            log.info("Not a fragmented MP4 (%s); windows will be cut by time after the upload", why)
        self.enabled = False
        self._buf = bytearray()

    def feed(self, data):
        if not self.enabled:
            return
        self._buf += data
        while self.enabled:
            box = self._next_box()
            if box is None:
                return
            self._on_box(*box)

    def _next_box(self):
        buf = self._buf
        if len(buf) < 8:
            return None
        size, kind = struct.unpack_from(">I4s", buf, 0)
        header = 8
        if size == 1:
            if len(buf) < 16:
                return None
            size = struct.unpack_from(">Q", buf, 8)[0]
            header = 16
        if kind == b"mdat" and self._moof is None:
            # Media before any moof: a regular mp4. Don't buffer what could be the whole file.
            self._disable("mdat without moof")
            return None
        if size == 0 or size < header:
            self._disable("unsupported box size")
            return None
        if len(buf) < size:
            return None
        box = bytes(buf[:size])
        del buf[:size]
        return kind, box, header

    def _on_box(self, kind, box, header):
        if not self._moov_seen:
            self._init += box
            if kind == b"moov":
                self._moov_seen = True
                payload = box[header:]
                if not _child(payload, 0, len(payload), b"mvex"):
                    self._disable("moov has no mvex")
                    return
                self._track = _video_track(payload)
                if self._track is None:
                    self._disable("no video track")
            return
        if kind == b"moof":
            self._moof = box
            t = _fragment_time(box[header:], self._track[0])
            self._moof_t = None if t is None else t / self._track[1]
        elif kind == b"mdat" and self._moof is not None:
            data, t = self._moof + box, self._moof_t
            self._moof = self._moof_t = None
            self._fragment(data, t)
        # Anything else (styp, sidx, free, mfra, ...) isn't needed to decode a window.

    def _fragment(self, data, t):
        if t is None:  # no video in this fragment: keep it with the open window
            if self._win is not None:
                self._win[2].append((None, data))
            return
        if self._origin is None:
            self._origin = t
        rel = t - self._origin
        if self._last_t is not None and rel > self._last_t:
            self._gap = rel - self._last_t
        self._last_t = rel
        mode = mode_at(rel, self.buffered_s)
        if self._win is not None:
            w_mode, w_start, _ = self._win
            if w_mode != mode or rel >= w_start + self.lengths[w_mode] - EPS:
                self._close(rel)
        if self._win is None:
            self._win = [mode, rel, []]
        self._win[2].append((rel, data))
        # Close as soon as the window is full instead of waiting for the next fragment
        # (which, live, arrives one fragment later). The next fragment's length is guessed
        # from the previous one; a wrong guess only shifts where the next window starts.
        if self._gap:
            w_mode, w_start, _ = self._win
            end = rel + self._gap
            limit = w_start + self.lengths[w_mode]
            if w_mode == BATCH and self.buffered_s is not None:
                limit = min(limit, self.buffered_s)
            if end >= limit - EPS:
                self._close(end)

    def _close(self, end):
        mode, start, frags = self._win
        self._win = None
        win_start = start
        trim_s = 0.0
        overlap_frags = []
        if self.overlap_s and self._history:
            want_start = max(0.0, start - self.overlap_s)
            overlap_frags = [(fs, fe, fd) for fs, fe, fd in self._history if fe > want_start + EPS and fs < start - EPS]
            if overlap_frags:
                win_start = want_start
                trim_s = max(0.0, want_start - overlap_frags[0][0])

        all_frags = [fd for _, _, fd in overlap_frags] + [fd for _, fd in frags]
        w = Window(
            self.windows,
            mode,
            round(win_start, 3),
            None if end is None else round(end, 3),
            self._init + b"".join(all_frags),
            len(all_frags),
            self.clock(),
            trim_s=round(trim_s, 3),
        )
        self.windows += 1

        if self.overlap_s:
            timed = [(i, fs) for i, (fs, _) in enumerate(frags) if fs is not None]
            for idx, (pos, fs) in enumerate(timed):
                fe = (
                    timed[idx + 1][1]
                    if idx + 1 < len(timed)
                    else (end if end is not None else (fs + self._gap if self._gap else fs))
                )
                # Include any trailing non-video fragments that belong to this fragment
                end_pos = timed[idx + 1][0] if idx + 1 < len(timed) else len(frags)
                chunk = b"".join(d for _, d in frags[pos:end_pos])
                self._history.append((fs, fe, chunk))
            if end is not None:
                cutoff = end - self.overlap_s - EPS
                self._history = [(fs, fe, fd) for fs, fe, fd in self._history if fe > cutoff]

        self.on_window(w)

    def close(self):
        """The body ended: hand over the last, partial window. Its end is estimated from the
        previous fragment's length (None if there was only one fragment)."""
        if self.enabled and self._win is not None:
            self._close(self._last_t + self._gap if self._gap else None)
        if self.enabled and self.windows == 0:
            self._disable("no fragments")
