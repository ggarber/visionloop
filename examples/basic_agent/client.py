"""The basic agent's client: sends the camera (or a video file) to the server in 4 s chunks and
prints what comes back: the agent's timeline as it grows, then its answer.

    python examples/basic_agent/client.py                         # the default camera
    python examples/basic_agent/client.py --source video.mp4      # a file, in real time (--fast: faster)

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
    # objects=None: no detection here, every chunk goes to the server, which detects.
    Client(args.url, objects=None, source=args.source, realtime=not args.fast).run(args.duration)


if __name__ == "__main__":
    main()
