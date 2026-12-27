"""Occupancy from the client's detections, with no model on the server: how many people were in
view in each chunk, for how long the place was occupied, and an alert (through a Notifier, so
it's throttled) when more people than --max-people are seen at once.

    python examples/occupancy/server.py                             # listens on ws://0.0.0.0:8765
    python examples/occupancy/server.py --max-people 2

Pair it with examples/occupancy/client.py, which sends its YOLO detections with their boxes.
"""

import argparse

from visionloop import AgentResult, ContextUpdate, DetectionResult, End, Graph, Node, fmt_time
from visionloop.agent import Context
from visionloop.notify import CallbackChannel, Notifier
from visionloop.transport import TransportNode


def people_in(detection, min_confidence=0.5):
    """People in a chunk: the most boxes of "person" in any one of its frames (YoloDetector's
    answers["boxes"]); without boxes (another detector), 1 if it was detected."""
    boxes = (detection.answers or {}).get("boxes")
    if boxes is None:
        return 1 if detection.detected else 0
    per_frame = {}
    for b in boxes:
        if b.get("label") == "person" and b.get("confidence", 0) >= min_confidence:
            per_frame[b.get("time")] = per_frame.get(b.get("time"), 0) + 1
    return max(per_frame.values(), default=0)


class Occupancy(Node):
    """DetectionResult -> a ContextUpdate per chunk ("2 people"), alerts over `max_people`, and a AgentResult
    with the totals at the end of the stream."""

    def __init__(self, notifier, max_people=1):
        self.notifier = notifier
        self.max_people = max_people
        self.context = Context()
        self.counts = {}  # chunk index -> (start_s, end_s, people)

    def setup(self):
        self.subscribe(DetectionResult, self.on_detection)
        self.subscribe(End, self.on_end)

    def on_detection(self, d):
        seg = d.segment
        n = people_in(d)
        end = seg.end_s if seg.end_s is not None else seg.start_s + d.duration_s
        self.counts[seg.index] = (seg.start_s, end, n)
        text = "nobody" if n == 0 else "1 person" if n == 1 else "%d people" % n
        self.publish(ContextUpdate(self.context.add(seg, text), seg))
        if n > self.max_people:
            # The Notifier drops near-duplicates and stops after max_per_video alerts.
            self.notifier.send("warning", "%s at %s (more than %d)" % (text, fmt_time(seg.start_s), self.max_people))

    def on_end(self, _):
        occupied = sum(e - s for s, e, n in self.counts.values() if n > 0)
        total = sum(e - s for s, e, _ in self.counts.values())
        peak = max((n for _, _, n in self.counts.values()), default=0)
        self.publish(
            AgentResult(
                "Occupied %s of %s; at most %d %s at once."
                % (fmt_time(occupied), fmt_time(total), peak, "person" if peak == 1 else "people"),
                [],
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--max-people", type=int, default=1, help="alert when more people than this are in view")
    args = p.parse_args()

    notifier = Notifier(
        [CallbackChannel(lambda n: print("*** ALERT [%s] %s" % (n["severity"], n["message"]), flush=True))],
        max_per_video=3,
    )
    link = TransportNode("ws://%s:%d" % (args.host, args.port), server=True, send=[ContextUpdate, AgentResult])
    occupancy = Occupancy(notifier, args.max_people)
    # The client's Detections are pushed into this graph; its video segments arrive too (they could
    # go to a DetectionNode and a VisionNode), but this server only needs the counts.
    graph = Graph([link, occupancy], name="server")
    graph.subscribe(ContextUpdate, lambda u: print(u.line, flush=True))
    graph.subscribe(AgentResult, lambda r: print("Answer:", r.text, flush=True))
    print("listening on ws://%s:%d" % (args.host, args.port), flush=True)
    link.ended.wait()  # the client stopped
    graph.close()  # End: Occupancy publishes the totals; they go back to the client, then the link closes


if __name__ == "__main__":
    main()
