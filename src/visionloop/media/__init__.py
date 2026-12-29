"""Media input: a camera or video file cut into media segments, and a ring buffer
that releases them around detections. A segment decodes its video into frames:
`await segment.decode()`."""

from .camera import MediaSource, camera_input
from .frames import DecodeError, contact_sheet, duration, extract, pick
from .ringbuffer import RingBuffer

__all__ = [
    "MediaSource",
    "DecodeError",
    "RingBuffer",
    "camera_input",
    "contact_sheet",
    "duration",
    "extract",
    "pick",
]
