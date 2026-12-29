"""A detector and a node of your own, no model or GPU needed: finds the chunks where the picture
is mostly bright, and sends one context line per chunk back to the client.

    python examples/print_detections/server.py                       # listens on ws://0.0.0.0:8765

Swap `BrightnessDetector` for `LayaDetector` or `YoloDetector`
to look for real objects.
"""

import argparse

from PIL import ImageStat

from visionloop import ContextUpdate, DetectionResult, Graph, Node
from visionloop.agent import Context
from visionloop.detection import DetectionNode, Detector
from visionloop.transport import TransportNode


class BrightnessDetector(Detector):
    """P(bright) = mean luminance of the frames, 0-1."""

    def detect(self, clip, query):
        p = sum(ImageStat.Stat(f.convert("L")).mean[0] for f in clip.frames) / len(clip.frames) / 255
        probs = {"bright": round(p, 4), "nothing": round(1 - p, 4)}
        return DetectionResult(
            detected=p >= query.threshold,
            probability=round(p, 4),
            label_probabilities=probs,
            targets=list(query.targets),
            answers={},
            duration_s=clip.duration_s,
            segment=clip,
        )


class Timeline(Node):
    """A node of your own: one context line per detection."""

    def __init__(self):
        self.context = Context()

    def setup(self):
        self.subscribe(DetectionResult, self.on_detection)

    def on_detection(self, d):
        self.publish(ContextUpdate(self.context.add(d.segment, d.short(), "detection"), d.segment))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    link = TransportNode("ws://%s:%d" % (args.host, args.port), server=True, send=[ContextUpdate])
    graph = Graph(
        [
            link,  # the client's chunks come in here, as MediaSegments
            DetectionNode(BrightnessDetector(), ["bright"], fps=1.0),  # decodes each chunk, then detects
            Timeline(),
        ],
        name="server",
    )
    graph.subscribe(ContextUpdate, lambda u: print(u.line, flush=True))
    print("listening on ws://%s:%d" % (args.host, args.port), flush=True)
    link.ended.wait()  # the client stopped
    graph.close()  # End, then the link closes


if __name__ == "__main__":
    main()
