"""Streams the camera (or a video file) to the server in 4 s chunks, every chunk: no detection on
the client. This is the default Client with no objects to look for.

    python examples/print_detections/client.py                       # the default camera
    python examples/print_detections/client.py --source video.mp4    # a file, in real time

Same as: visionloop-client ws://127.0.0.1:8765 --objects ''
"""

import argparse

from visionloop.client import Client


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="ws://127.0.0.1:8765")
    p.add_argument("--source", help="a video file instead of the camera")
    p.add_argument("--duration", type=float, help="seconds to record (default: until Ctrl-C)")
    args = p.parse_args()
    # The server's context lines are printed as they arrive.
    Client(args.url, objects=None, source=args.source).run(args.duration)


if __name__ == "__main__":
    main()
