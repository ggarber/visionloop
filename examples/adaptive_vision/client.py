"""Sends the camera (or a video file) to the adaptive_vision server in 4 s chunks and prints what
comes back: the timeline, the agent's tool calls (set_vision_focus) and its answers.

    python examples/adaptive_vision/client.py                     # the default camera
    python examples/adaptive_vision/client.py --source video.mp4 --fast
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
    Client(args.url, objects=None, source=args.source, realtime=not args.fast).run(args.duration)


if __name__ == "__main__":
    main()
