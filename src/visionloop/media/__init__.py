"""Media input: a camera or a stream (audio and video) cut into media segments, and a ring buffer
that releases them around detections. A segment decodes its video into frames:
`await segment.decode()`."""

from .camera import MediaSource, camera_input
from .frames import DecodeError, contact_sheet, duration, extract, pick
from .ringbuffer import RingBuffer
from .source import StreamSource

__all__ = [
    "MediaSource",
    "DecodeError",
    "RingBuffer",
    "StreamSource",
    "camera_input",
    "contact_sheet",
    "duration",
    "extract",
    "pick",
]
