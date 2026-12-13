"""One agent split across two machines. This side (e.g. a camera) records and detects objects,
and sends only the detections: the video never leaves it. The server plans with them.

    pip install visionloop
    python examples/distributed/client.py                            # the default camera
    python examples/distributed/client.py --source video.mp4 --url ws://SERVER:8765

DetectionResult: the default "motion" needs no model (it reports "movement" when frames change);
--detector yolo looks for --objects with YOLO.
Set TRACE=1 to see every item this side publishes and every node that handles it.
"""

import argparse

from PIL import ImageChops, ImageStat

from visionloop import AgentResult, ContextUpdate, DetectionResult, End, Graph, ToolResponse
from visionloop.detection import DetectionNode, Detector
from visionloop.media import MediaSource
from visionloop.transport import TransportNode


class MotionDetector(Detector):
    """P(movement) from how much consecutive frames differ: no model needed."""

    def detect(self, clip, query):
        diffs = [ImageStat.Stat(ImageChops.difference(a.convert("L"), b.convert("L"))).mean[0] / 255
                 for a, b in zip(clip.frames, clip.frames[1:], strict=False)]
        p = min(1.0, 10 * max(diffs, default=0.0))
        return DetectionResult(detected=p >= query.threshold, probability=round(p, 4),
                         label_probabilities={"movement": round(p, 4), "nothing": round(1 - p, 4)},
                         targets=list(query.targets), answers={}, duration_s=clip.duration_s,
                         segment=clip.segment)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="ws://127.0.0.1:8765")
    p.add_argument("--source", help="a video file instead of the camera")
    p.add_argument("--duration", type=float, help="seconds to record (default: until Ctrl-C)")
    p.add_argument("--detector", choices=("motion", "yolo"), default="motion")
    p.add_argument("--objects", default="person", help="what YOLO looks for (comma-separated)")
    p.add_argument("--timeout", type=float, default=120)
    args = p.parse_args()

    if args.detector == "yolo":
        detection = DetectionNode(args.objects)                           # YoloDetector by default
    else:
        detection = DetectionNode(["movement"], MotionDetector(), threshold=0.3)
    camera = MediaSource(source=args.source)                          # 4 s chunks
    link = TransportNode(args.url, send=[DetectionResult, End])              # detections and the end go to the server
    graph = Graph([camera, detection, link], name="client")
    graph.subscribe(DetectionResult, lambda d: print("client  detected  ", d.segment.index, d.short(), flush=True))
    if not link.wait_connected(timeout=30):
        graph.cancel(wait=True)
        raise SystemExit("could not connect to %s" % args.url)

    camera.start()
    try:
        camera.wait(args.duration)          # a file ends by itself; a camera runs until Ctrl-C
    except KeyboardInterrupt:
        pass
    camera.stop()
    graph.end()                             # End goes to the server; the link stays open

    response = link.wait(AgentResult, timeout=args.timeout)   # the server's answer comes back
    for update in link.received(ContextUpdate):
        print("server  context   ", update.line)
    for call in link.received(ToolResponse):
        print("server  tool      ", call.name, call.arguments)
    print("server  response  ", response.text if response else "(none)")
    graph.close()                           # disconnects and removes the camera's chunks


if __name__ == "__main__":
    main()
