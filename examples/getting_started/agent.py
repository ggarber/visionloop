"""Getting started: a whole agent in one process using YOLO and Qwen3.5.

    pip install visionloop                       # plus ffmpeg on PATH
    python examples/getting_started/agent.py --source video.mp4

A video file goes through a MediaSource in 1 s chunks; a DetectionNode (YOLO) checks each chunk for
a person, a VisionNode (Qwen3.5) describes what happens, and an AgentNode calls send_alert if needed.
Pass --model openai to use OpenAIModel instead of local Qwen3.5.
"""

import argparse
import os
import subprocess
import tempfile

from visionloop import Graph
from visionloop.agent import AgentNode, tool
from visionloop.detection import DetectionNode, YoloDetector
from visionloop.media import MediaSource
from visionloop.models import HostedModel, OpenAIModel
from visionloop.vision import VisionNode


def test_video(path, seconds=8):
    """8 s synthetic test video (for smoke-testing without --source)."""
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=320x240:r=10:d=%d" % seconds,
            "-pix_fmt",
            "yuv420p",
            path,
        ],
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", help="a video file (default: a generated test video)")
    p.add_argument("--model", choices=["hosted", "openai"], default="hosted")
    args = p.parse_args()

    workdir = tempfile.mkdtemp()
    source = args.source or os.path.join(workdir, "test.mp4")
    if not args.source:
        test_video(source)

    @tool
    def send_alert(message: str) -> dict:
        """Notify the owner."""
        print("ALERT  ", message, flush=True)
        return {"delivered": True}

    model = OpenAIModel() if args.model == "openai" else HostedModel()
    camera = MediaSource(source=source, realtime=False, workdir=workdir)

    with Graph(
        [
            camera,
            DetectionNode(YoloDetector(), ["person"]),
            VisionNode(model, "Describe what people do in one or two sentences."),
            AgentNode(model, "You watch a camera. Call send_alert if a person is there.", toolset=[send_alert]),
        ]
    ):
        camera.start()
        camera.wait()

    if not args.source:
        os.remove(source)
    os.rmdir(workdir)


if __name__ == "__main__":
    main()
