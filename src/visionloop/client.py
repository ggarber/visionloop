"""The default client: records the camera, keeps the last seconds in a ring buffer, detects
objects, and sends the video around each detection to a server.

    MediaSource ► DetectionNode ► TransportNode (RingBuffer) ═══► server

As a class:

    from visionloop.client import Client

    Client("ws://server:8765", objects=["person"]).run()          # until Ctrl-C

From the command line:

    visionloop-client ws://server:8765 --objects person,dog
    python -m visionloop.client ws://server:8765 --source video.mp4

The video goes in chunks of `chunk_s` seconds. While nothing is detected the client sends
nothing and keeps the last `buffer_s` seconds; when an object is detected it sends those
(mode "batch"), then the live chunks (mode "realtime") until nothing has been detected for
`idle_s` seconds. With no objects it sends every chunk. The server gets plain
MediaSegments, and what it sends back (context lines, tool calls, its answer) is printed.
"""

import argparse
import logging
import sys

from .data import AgentResult, ContextUpdate, DetectionResult, End, Error, MediaSegment, ToolResponse, fmt_time
from .graph import Graph
from .media import MediaSource
from .transport import TransportNode

log = logging.getLogger(__name__)


def describe_received(item):
    """One line for something the server sent, or None to skip it."""
    if isinstance(item, ContextUpdate):
        return "server   context  %s" % item.line
    if isinstance(item, ToolResponse):
        return "server   tool     %s %s -> %s" % (item.name, item.arguments, item.result)
    if isinstance(item, AgentResult):
        return "server   answer   %s" % (item.text or "(no text)")
    if isinstance(item, Error):
        return "server   error    %s: %s" % (item.node, item.message)
    return None


class Client:
    """MediaSource ► DetectionNode ► TransportNode (with internal RingBuffer), in one graph.

    `url`: the server (ws://host:port) or a Transport. `objects`: what to detect (COCO names for
    the default YOLO detector); empty or None sends every chunk. `detector`: any Detector
    (default YoloDetector). `device` / `source`: the camera (default: the default camera), or a
    video file to stream instead. `nodes`: more nodes, added after the detection node.
    `send`: more data types to send (e.g. DetectionResult). `on_receive(item)`: called with everything
    the server sends (default: prints it). Other options go to MediaSource."""

    def __init__(
        self,
        url,
        objects=("person",),
        detector=None,
        device=None,
        source=None,
        chunk_s=1.0,
        buffer_s=8.0,
        idle_s=15.0,
        threshold=0.5,
        detect_fps=1.0,
        nodes=(),
        send=(),
        on_receive=None,
        trace=None,
        **camera_options,
    ):
        from .detection import DetectionNode

        self.camera = MediaSource(device=device, source=source, chunk_s=chunk_s, **camera_options)
        self.detection = DetectionNode(objects, detector, threshold=threshold, fps=detect_fps) if objects else None
        self.link = TransportNode(
            url,
            send=[MediaSegment, End, *send],
            buffer_s=buffer_s,
            idle_s=idle_s,
            on_receive=on_receive or self._print,
        )
        chain = [self.camera] + ([self.detection] if self.detection else []) + list(nodes) + [self.link]
        self.graph = Graph(chain, name="client", trace=trace)
        self.response = None
        self._stopped = False

    @property
    def ring(self):
        return self.link._ring

    @staticmethod
    def _print(item):
        line = describe_received(item)
        if line:
            print(line, flush=True)

    def start(self, connect_timeout=30.0):
        """Connects to the server, then starts recording."""
        if not self.link.wait_connected(connect_timeout):
            self._stopped = True
            self.graph.cancel(wait=True)  # releases the link and the camera's folder
            raise ConnectionError("could not connect to the server")
        self.camera.start()
        return self

    def stop(self, response_timeout=60.0):
        """Stops recording, sends the last chunk and the end of the stream, waits up to
        `response_timeout` s for the server's AgentResult (or for it to disconnect), then closes the
        graph (the link, the camera's temporary folder). Returns the AgentResult, or None."""
        if self._stopped:
            return self.response
        self._stopped = True
        self.camera.stop()
        self.graph.end()  # End goes to the server; the link stays open
        if response_timeout:
            self.response = self.link.wait(AgentResult, timeout=response_timeout)
        self.graph.close()  # releases every node
        return self.response

    def run(self, duration=None, response_timeout=60.0):
        """start(), then record until `duration` seconds pass, a file source ends, or Ctrl-C;
        then stop(). Returns the server's AgentResult, or None."""
        self.start()
        try:
            self.camera.wait(duration)
        except KeyboardInterrupt:
            pass
        finally:
            response = self.stop(response_timeout)
        return response

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="visionloop-client",
        description="Record the camera in chunks, detect objects, and send the video around each detection "
        "to a VisionLoop server.",
    )
    p.add_argument("url", help="the server, e.g. ws://127.0.0.1:8765")
    p.add_argument(
        "--objects",
        default="person",
        help="comma-separated objects to detect (COCO names for YOLO); '' sends every chunk",
    )
    p.add_argument("--chunk", type=float, default=1.0, help="chunk length in seconds (default 1)")
    p.add_argument("--buffer", type=float, default=8.0, help="seconds kept before a detection (default 8)")
    p.add_argument("--idle", type=float, default=15.0, help="stop sending after this many seconds without a detection")
    p.add_argument("--threshold", type=float, default=0.5, help="detection confidence (default 0.5)")
    p.add_argument("--device", help="camera index or name (default: the default camera)")
    p.add_argument("--source", help="stream this video file instead of the camera")
    p.add_argument("--fast", action="store_true", help="read --source as fast as possible instead of in real time")
    p.add_argument("--fps", type=float, default=15, help="frames per second recorded (default 15)")
    p.add_argument("--duration", type=float, help="stop after this many seconds (default: Ctrl-C)")
    p.add_argument("--timeout", type=float, default=60, help="seconds to wait for the server's answer at the end")
    p.add_argument("-v", "--verbose", action="store_true", help="log what the client does")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(name)s %(message)s"
    )
    objects = [o.strip() for o in args.objects.split(",") if o.strip()]
    client = Client(
        args.url,
        objects=objects,
        device=args.device,
        source=args.source,
        chunk_s=args.chunk,
        buffer_s=args.buffer,
        idle_s=args.idle,
        threshold=args.threshold,
        fps=args.fps,
        realtime=not args.fast,
    )
    client.graph.subscribe(
        DetectionResult, lambda d: print("client   detect   #%d %s" % (d.segment.index, d.short()), flush=True)
    )
    client.graph.subscribe(
        MediaSegment,
        lambda r: print(
            "client   send     #%d %s %s-%s"
            % (
                r.index,
                r.mode,
                fmt_time(r.start_s),
                fmt_time(r.end_s or r.start_s),
            ),
            flush=True,
        ),
    )
    where = args.source or "camera %s" % (args.device or "(default)")
    print(
        "client   %s -> %s, detecting %s" % (where, args.url, ", ".join(objects) or "nothing (sending everything)"),
        flush=True,
    )
    try:
        client.run(args.duration, response_timeout=args.timeout)
    except ConnectionError as e:
        print("client   %s: %s" % (e, args.url), file=sys.stderr)
        return 1
    if client.camera.error and not client.camera.chunks:
        print("client   ffmpeg failed: %s" % client.camera.error[-500:], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
