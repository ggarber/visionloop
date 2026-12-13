"""Streams every chunk of the camera (or a file) to the dynamic_tools server: no detection here, the
server detects motion itself and its planner changes its own tools.

    python examples/dynamic_tools/client.py                         # the default camera
    python examples/dynamic_tools/client.py --source video.mp4 --fast

Same as: visionloop-client ws://127.0.0.1:8765 --objects ''
"""

import argparse

from visionloop.client import Client


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="ws://127.0.0.1:8765")
    p.add_argument("--source", help="a video file instead of the camera")
    p.add_argument("--fast", action="store_true", help="read --source as fast as possible")
    p.add_argument("--duration", type=float, help="seconds to record (default: until Ctrl-C)")
    args = p.parse_args()
    response = Client(args.url, objects=None, source=args.source, realtime=not args.fast).run(args.duration)
    print("answer:", response.text if response else "(none)")


if __name__ == "__main__":
    main()
