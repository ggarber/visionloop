"""The default client, also sending its YOLO detections (with every box) to the server, which counts
the people in each chunk. The video goes too: the 8 s before someone appears, then live.

    pip install visionloop
    python examples/occupancy/client.py                             # the default camera
    python examples/occupancy/client.py --source video.mp4 --url ws://SERVER:8765
"""

import argparse

from visionloop import DetectionResult
from visionloop.client import Client


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="ws://127.0.0.1:8765")
    p.add_argument("--source", help="a video file instead of the camera")
    p.add_argument("--fast", action="store_true", help="read --source as fast as possible")
    p.add_argument("--duration", type=float, help="seconds to record (default: until Ctrl-C)")
    args = p.parse_args()
    # send=[DetectionResult]: every chunk's detection goes to the server, also while nothing is released,
    # so the server sees the empty chunks too. idle_s=None: once someone appears, keep sending.
    client = Client(args.url, objects=["person"], send=[DetectionResult], idle_s=None, source=args.source,
                    realtime=not args.fast)
    response = client.run(args.duration)
    print("answer:", response.text if response else "(none)")


if __name__ == "__main__":
    main()
