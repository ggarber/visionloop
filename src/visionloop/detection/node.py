import dataclasses
import time

from ..data import MediaSegment
from ..graph import Node, prepare
from .base import Query

OBJECTS_THRESHOLD = 0.5


def objects_query(objects, threshold=None):
    """A Query for "is any of these objects in the clip?": each name is its own label and target.
    `objects` is a list of names or one comma-separated string."""
    if isinstance(objects, str):
        objects = [o.strip() for o in objects.split(",") if o.strip()]
    objects = [str(o) for o in objects]
    if not objects:
        raise ValueError("DetectionNode needs a Query or at least one object to detect")
    return Query(criteria={o: o for o in objects}, targets=objects,
                 threshold=OBJECTS_THRESHOLD if threshold is None else threshold)


class DetectionNode(Node):
    """MediaSegment -> VideoClip, DetectionResult, for every segment. Timing: detect_s.

    What to look for, `query`:

    - a `Query` (labels described in words, with a "nothing" label, its targets and threshold), for
      detectors that read descriptions such as LayaDetector and OpenAIDetector;
    - or object names, `["person", "dog"]` or `"person, dog"`: is any of them in the segment? Each
      name is a label and a target, and `threshold` defaults to 0.5. With the default YOLO detector
      the names are COCO classes.

    `detector` is any Detector, YoloDetector() by default (built here, loaded when the graph is
    built or on first use). `threshold` overrides the query's. `name` names the node (e.g. when a
    graph has two).

    It decodes the segment (`await segment.decode(fps, max_count, max_px)`: decoded once per set of
    options and shared with any other node that asks for the same) and publishes the VideoClip
    first, so nodes that count or keep frames can subscribe to it. Then it runs the detector and
    publishes the DetectionResult, with `.clip` set: a VisionNode later in the graph describes those
    frames. It works right after a MediaSource or a RingBuffer on a camera, and right after a
    TransportNode on a server. A segment that can't be decoded becomes an Error (DecodeError, a
    ValueError)."""

    def __init__(self, query, detector=None, threshold=None, fps=2.0, max_count=32, max_px=512, name=None):
        if isinstance(query, Query):
            if threshold is not None:
                query = dataclasses.replace(query, threshold=threshold)
        else:
            query = objects_query(query, threshold)
        if detector is None:
            from .yolo import YoloDetector

            detector = YoloDetector()
        self.query = query
        self.detector = detector
        self.opts = {"fps": fps, "max_count": max_count, "max_px": max_px}
        if name:
            self.name = name

    @property
    def objects(self):
        """The labels that count (the query's targets)."""
        return list(self.query.targets)

    def setup(self):
        self.subscribe(MediaSegment, self.on_segment)

    def prepare(self):
        """The detector downloads and loads its model now (Graph(..., prepare=True))."""
        prepare(self.detector)

    async def on_segment(self, seg):
        clip = await seg.decode(**self.opts)
        await self.publish(clip)
        started = time.monotonic()
        detection = self.detector.detect(clip, self.query)
        seg.timings["detect_s"] = round(time.monotonic() - started, 2)
        detection.segment, detection.clip = seg, clip
        await self.publish(detection)
