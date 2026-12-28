"""Data objects <-> wire messages, so a TransportNode can send them to another process.

JSON messages are {"type": <name>, "data": {...}}. Messages with a media payload (a
MediaSegment with a video file) are sent as binary frames: 4-byte big-endian header length +
UTF-8 JSON header + raw media bytes. Objects that point to others (a DetectionResult's segment)
carry the segment's metadata only, not its media. Apps register codecs for their own types with
`register`; a plain dataclass whose fields are JSON-friendly needs no functions.
"""

import dataclasses
import json
import os
import shutil
import subprocess
import tempfile
import threading

from ..data import (
    AgentResult,
    ContextUpdate,
    DetectionResult,
    End,
    Error,
    MediaSegment,
    ToolRequest,
    ToolResponse,
    VisionResult,
)

_CODECS = {}  # name -> (cls, encode, decode)
_NAMES = {}  # cls -> name
_ALIASES = {}  # cls -> function turning an instance into an object of a registered type


def register(cls, encode=None, decode=None, name=None):
    """Lets `cls` travel: `encode(obj) -> dict` and `decode(dict, ctx) -> obj`. Without them, the
    dataclass fields are sent as they are (they must be JSON-serializable), except `source`, which
    never travels: on the receiving side it is the TransportNode that pushed the event."""
    name = name or cls.__name__
    encode = encode or (
        lambda obj: {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj) if f.name != "source"}
    )
    decode = decode or (lambda data, ctx: cls(**data))
    _CODECS[name] = (cls, encode, decode)
    _NAMES[cls] = name


def send_as(cls, convert):
    """Instances of `cls` are sent as `convert(obj)`, an object of a registered type: the peer
    receives that type (e.g. a ReleasedSegment arrives as its MediaSegment)."""
    _ALIASES[cls] = convert


def can_send(cls):
    return cls in _NAMES or cls in _ALIASES


def wire_name(cls):
    """Wire name for a registered class, or None if not registered."""
    return _NAMES.get(cls)


def resolve(name):
    """Class for a wire name, or None if unknown."""
    entry = _CODECS.get(name)
    return None if entry is None else entry[0]


def encode(obj):
    convert = _ALIASES.get(type(obj))
    if convert is not None:
        obj = convert(obj)
    name = _NAMES.get(type(obj))
    if name is None:
        raise TypeError("no codec for %s: register it with visionloop.transport.register" % type(obj).__name__)
    encoded = _CODECS[name][1](obj)
    if isinstance(encoded, tuple):
        data, payload = encoded
        header = json.dumps({"type": name, "data": data}, default=str, separators=(",", ":")).encode("utf-8")
        return len(header).to_bytes(4, "big") + header + payload
    return {"type": name, "data": encoded}


def split_binary(message):
    """Splits a binary frame into `(header_dict, payload_bytes)`."""
    raw = bytes(message)
    if len(raw) < 4:
        raise ValueError("truncated binary message")
    header_len = int.from_bytes(raw[:4], "big")
    header = json.loads(raw[4 : 4 + header_len].decode("utf-8"))
    return header, raw[4 + header_len :]


def pack_binary(header, payload):
    """Packs `(header_dict, payload_bytes)` into a binary frame."""
    encoded = json.dumps(header, default=str, separators=(",", ":")).encode("utf-8")
    return len(encoded).to_bytes(4, "big") + encoded + payload


def decode(message, ctx):
    """`ctx` is a DecodeContext (where received media files go)."""
    if isinstance(message, (bytes, bytearray, memoryview)):
        header, payload = split_binary(message)
        name = header.get("type")
        data = dict(header.get("data") or {})
        data["_media"] = payload
    else:
        name = message.get("type")
        data = dict(message.get("data") or {})
    if name not in _CODECS:
        raise ValueError("unknown message type %r" % name)
    return _CODECS[name][2](data, ctx)


def decode_streamed(header, path, ctx):
    """Decodes a streamed binary message whose payload was already written to `path`."""
    name = header.get("type")
    if name not in _CODECS:
        raise ValueError("unknown message type %r" % name)
    data = dict(header.get("data") or {})
    data["_media_path"] = path
    return _CODECS[name][2](data, ctx)


class DecodeContext:
    """Where a receiving node writes the media it gets (segment files)."""

    def __init__(self, workdir=None):
        self.dir = tempfile.mkdtemp(prefix="visionloop-recv-", dir=workdir)
        self._n = 0
        self._lock = threading.Lock()

    def next_path(self, suffix=".mp4"):
        with self._lock:
            self._n += 1
            n = self._n
        return os.path.join(self.dir, "%05d%s" % (n, suffix))

    def open_file(self, suffix=".mp4"):
        path = self.next_path(suffix)
        return path, open(path, "wb")

    def write(self, data, suffix=".mp4"):
        path = self.next_path(suffix)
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
    return data if media is None else (data, media)


def _decode_segment(data, ctx):
    media_path = data.pop("_media_path", None)
    media = data.pop("_media", None)
    seg = MediaSegment(**data)
    if media_path is not None:
        seg.path = media_path
    elif media is not None:
        seg.path = ctx.write(media)
    return seg


# -- results -----------------------------------------------------------------------
def _encode_detection(d):
    return {**d.to_dict(), "segment": segment_meta(d.segment)}


def _decode_detection(data, ctx):
    seg = segment_from_meta(data.pop("segment", None))
    return DetectionResult(**data, segment=seg)


def _encode_vision(v):
    return {
        "text": v.text,
        "segment": segment_meta(v.segment),
        "detection": _encode_detection(v.detection) if v.detection else None,
    }


def _decode_vision(data, ctx):
    det = _decode_detection(dict(data["detection"]), ctx) if data.get("detection") else None
    return VisionResult(data["text"], segment_from_meta(data.get("segment")), det)


def _encode_error(e):
    return {"node": e.node, "message": e.message, "segment": segment_meta(e.segment)}


def _decode_error(data, ctx):
    return Error(data["node"], None, RuntimeError(data["message"]), segment_from_meta(data.get("segment")))


register(MediaSegment, _encode_segment, _decode_segment)
register(DetectionResult, _encode_detection, _decode_detection)
register(VisionResult, _encode_vision, _decode_vision)
register(
    ContextUpdate,
    lambda u: {"line": u.line, "segment": segment_meta(u.segment)},
    lambda d, ctx: ContextUpdate(d["line"], segment_from_meta(d.get("segment"))),
)
register(ToolRequest)
register(ToolResponse)
register(AgentResult)
register(End, lambda e: {"graph": e.graph}, lambda d, ctx: End(d.get("graph", "")))
register(Error, _encode_error, _decode_error)
