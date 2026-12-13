"""Data objects <-> JSON messages, so a TransportNode can send them to another process.

A message is {"type": <name>, "data": {...}}. Every built-in data type has a codec, media
included: a MediaSegment carries its video file (base64), a VideoClip its frames (JPEG,
base64). Objects that point to others (a DetectionResult's segment and clip) carry the segment's
metadata only, not its media. Apps register codecs for their own types with `register`; a plain
dataclass whose fields are JSON-friendly needs no functions.
"""

import base64
import dataclasses
import io
import os
import shutil
import subprocess
import tempfile

from ..data import (
    AgentResult,
    ContextUpdate,
    DetectionResult,
    End,
    Error,
    MediaSegment,
    ReleasedSegment,
    ToolRequest,
    ToolResponse,
    VideoClip,
    VisionResult,
)

_CODECS = {}   # name -> (cls, encode, decode)
_NAMES = {}    # cls -> name
_ALIASES = {}  # cls -> function turning an instance into an object of a registered type


def register(cls, encode=None, decode=None, name=None):
    """Lets `cls` travel: `encode(obj) -> dict` and `decode(dict, ctx) -> obj`. Without them, the
    dataclass fields are sent as they are (they must be JSON-serializable), except `source`, which
    never travels: on the receiving side it is the TransportNode that pushed the event."""
    name = name or cls.__name__
    encode = encode or (lambda obj: {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)
                                     if f.name != "source"})
    decode = decode or (lambda data, ctx: cls(**data))
    _CODECS[name] = (cls, encode, decode)
    _NAMES[cls] = name


def send_as(cls, convert):
    """Instances of `cls` are sent as `convert(obj)`, an object of a registered type: the peer
    receives that type (e.g. a ReleasedSegment arrives as its MediaSegment)."""
    _ALIASES[cls] = convert


def can_send(cls):
    return cls in _NAMES or cls in _ALIASES


def encode(obj):
    convert = _ALIASES.get(type(obj))
    if convert is not None:
        obj = convert(obj)
    name = _NAMES.get(type(obj))
    if name is None:
        raise TypeError("no codec for %s: register it with visionloop.transport.register" % type(obj).__name__)
    return {"type": name, "data": _CODECS[name][1](obj)}


def decode(message, ctx):
    """`ctx` is a DecodeContext (where received media files go)."""
    name = message.get("type")
    if name not in _CODECS:
        raise ValueError("unknown message type %r" % name)
    return _CODECS[name][2](message.get("data") or {}, ctx)


class DecodeContext:
    """Where a receiving node writes the media it gets (segment files)."""

    def __init__(self, workdir=None):
        self.dir = tempfile.mkdtemp(prefix="visionloop-recv-", dir=workdir)
        self._n = 0

    def write(self, data, suffix=".mp4"):
        self._n += 1
        path = os.path.join(self.dir, "%05d%s" % (self._n, suffix))
        with open(path, "wb") as f:
            f.write(data)
        return path

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)


# -- segments --------------------------------------------------------------------
_SEGMENT_FIELDS = ("index", "mode", "start_s", "end_s", "fragments", "timings")


def segment_meta(seg):
    return None if seg is None else {k: getattr(seg, k) for k in _SEGMENT_FIELDS}


def segment_from_meta(meta):
    return None if meta is None else MediaSegment(**meta)


def _segment_media(seg):
    """The segment's own video bytes: its file, or (cut=True) its part of the whole video."""
    if not seg.path or not os.path.exists(seg.path):
        return None
    if not seg.cut:
        with open(seg.path, "rb") as f:
            return f.read()
    out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out.close()
    try:
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", "%.3f" % seg.start_s]
        if seg.length_s is not None:
            cmd += ["-t", "%.3f" % seg.length_s]
        cmd += ["-i", seg.path, "-c:v", "libx264", "-preset", "ultrafast", "-an", out.name]
        subprocess.run(cmd, check=True, capture_output=True)
        with open(out.name, "rb") as f:
            return f.read()
    finally:
        os.remove(out.name)


def _encode_segment(seg):
    data = segment_meta(seg)
    media = _segment_media(seg)
    data["media"] = base64.b64encode(media).decode("ascii") if media is not None else None
    return data


def _decode_segment(data, ctx):
    media = data.pop("media", None)
    seg = MediaSegment(**data)
    if media is not None:
        seg.path = ctx.write(base64.b64decode(media))
    return seg


# -- frames --------------------------------------------------------------------------
def _encode_clip(clip):
    frames = []
    for f in clip.frames:
        buf = io.BytesIO()
        f.save(buf, format="JPEG", quality=85)
        frames.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return {"frames": frames, "times": clip.times, "duration_s": clip.duration_s, "fps": clip.fps,
            "segment": segment_meta(clip.segment)}


def _decode_clip(data, ctx):
    from PIL import Image

    frames = []
    for b64 in data["frames"]:
        with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
            frames.append(im.convert("RGB"))
    return VideoClip(frames, data["times"], data["duration_s"], data["fps"], segment_from_meta(data["segment"]))


# -- results -----------------------------------------------------------------------
def _encode_detection(d):
    return {**d.to_dict(), "segment": segment_meta(d.segment)}


def _decode_detection(data, ctx):
    seg = segment_from_meta(data.pop("segment", None))
    return DetectionResult(**data, segment=seg)


def _encode_vision(v):
    return {"text": v.text, "segment": segment_meta(v.segment),
            "detection": _encode_detection(v.detection) if v.detection else None}


def _decode_vision(data, ctx):
    det = _decode_detection(dict(data["detection"]), ctx) if data.get("detection") else None
    return VisionResult(data["text"], segment_from_meta(data.get("segment")), det)


def _encode_error(e):
    return {"node": e.node, "message": e.message, "segment": segment_meta(e.segment)}


def _decode_error(data, ctx):
    return Error(data["node"], None, RuntimeError(data["message"]), segment_from_meta(data.get("segment")))


register(MediaSegment, _encode_segment, _decode_segment)
send_as(ReleasedSegment, lambda r: r.segment)
register(VideoClip, _encode_clip, _decode_clip)
register(DetectionResult, _encode_detection, _decode_detection)
register(VisionResult, _encode_vision, _decode_vision)
register(ContextUpdate, lambda u: {"line": u.line, "segment": segment_meta(u.segment)},
         lambda d, ctx: ContextUpdate(d["line"], segment_from_meta(d.get("segment"))))
register(ToolRequest)
register(ToolResponse)
register(AgentResult)
register(End, lambda e: {"graph": e.graph}, lambda d, ctx: End(d.get("graph", "")))
register(Error, _encode_error, _decode_error)
