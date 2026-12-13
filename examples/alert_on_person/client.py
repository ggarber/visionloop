"""The default client: records the camera in 4 s chunks, detects people with YOLO, and sends the
8 s before a person appears, then the live video, to the server.

    pip install visionloop
    python examples/alert_on_person/client.py                        # the default camera
    python examples/alert_on_person/client.py --source video.mp4

Same as: visionloop-client ws://127.0.0.1:8765 --objects person
"""

import argparse

from visionloop.client import Client


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="ws://127.0.0.1:8765")
    p.add_argument("--source", help="a video file instead of the camera")
    p.add_argument("--duration", type=float, help="seconds to record (default: until Ctrl-C)")
    args = p.parse_args()
    client = Client(args.url, objects=["person"], source=args.source)   # 4 s chunks, 8 s buffer, 15 s idle
    response = client.run(args.duration)    # prints the server's context lines and tool calls as they come
    print("answer:", response.text if response else "(none)")


if __name__ == "__main__":
    main()
