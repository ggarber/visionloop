"""Decode a video once into evenly spaced frames, shared by every node that looks at it."""

import glob
import json
import math
import os
import shutil
import subprocess
import tempfile

from PIL import Image

from ..data import MediaSegment


class DecodeError(ValueError):
    """The video (or the part asked for) couldn't be decoded."""


def duration(path):
    """Seconds of media in `path`; raises ValueError if it can't be read or has no video."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", path],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        raise DecodeError("could not decode video: %s" % out.stderr.strip()[-300:])
    info = json.loads(out.stdout or "{}")
    if "video" not in {s.get("codec_type") for s in info.get("streams", [])}:
        raise DecodeError("upload has no video stream")
    return float(info.get("format", {}).get("duration") or 0.0)


def extract(path, start=None, length=None, known_duration=None, fps=2.0, max_count=32, max_px=512):
    """A decoded MediaSegment of `path`, or of `length` seconds from `start` when given: frames
    sampled at `fps` (fewer for long clips, at most `max_count`), longest edge at most `max_px`.

    `known_duration` overrides the probed duration: a window cut out of a fragmented MP4 keeps
    its media timestamps, and ffprobe then reports the time from 0 to its end."""
    if length is not None:
        known_duration = length
    dur = known_duration if known_duration else duration(path)
    fps = fps if dur <= 0 else min(fps, max_count / dur)
    tmp = tempfile.mkdtemp(dir=os.path.dirname(path))
    try:
        seek = []
        if start is not None:
            seek += ["-ss", "%.3f" % start]
        if length is not None:
            seek += ["-t", "%.3f" % length]
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            *seek,
            "-i",
            path,
            "-vf",
            "fps=%f,scale=w=%d:h=%d:force_original_aspect_ratio=decrease" % (fps, max_px, max_px),
            "-frames:v",
            str(max_count),
            "-q:v",
            "3",
            os.path.join(tmp, "%04d.jpg"),
        ]
        out = subprocess.run(cmd, capture_output=True, text=True)
        files = sorted(glob.glob(os.path.join(tmp, "*.jpg")))
        if out.returncode != 0 or not files:
            raise DecodeError("could not decode video: %s" % out.stderr.strip()[-300:])
        frames = []
        for f in files:
            with Image.open(f) as im:
                frames.append(im.convert("RGB"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    dur = round(dur, 2)
    return MediaSegment(
        0,
        "",
        0.0,
        dur,
        path=path,
        frames=frames,
        times=[round(i / fps, 2) for i in range(len(frames))],
        duration_s=dur,
        fps=fps,
    )


def pick(clip, n):
    """`n` evenly spaced frames (and their times) from the clip."""
    if len(clip.frames) <= n:
        return clip.frames, clip.times
    idx = [int((i + 0.5) * len(clip.frames) / n) for i in range(n)]
    return [clip.frames[i] for i in idx], [clip.times[i] for i in idx]


def contact_sheet(frames, cell=512, columns=None, background=(0, 0, 0)):
    """The frames tiled into one image, in order, left to right then top to bottom: `columns`
    (default: the square root, rounded up) cells of `cell` x `cell` pixels, each frame scaled
    down to fit and centered."""
    if not frames:
        raise ValueError("contact_sheet needs at least one frame")
    columns = columns or math.ceil(math.sqrt(len(frames)))
    rows = math.ceil(len(frames) / columns)
    sheet = Image.new("RGB", (columns * cell, rows * cell), background)
    for i, frame in enumerate(frames):
        im = frame.convert("RGB")
        im.thumbnail((cell, cell))
        x, y = (i % columns) * cell, (i // columns) * cell
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
    return sheet
