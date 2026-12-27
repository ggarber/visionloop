"""Getting started: a whole agent in one process, without a GPU or API keys.

    pip install visionloop                       # plus ffmpeg on PATH
    python examples/getting_started/agent.py                  # makes a 12 s test video first
    python examples/getting_started/agent.py --source video.mp4

A file goes through a MediaSource in 4 s chunks; a DetectionNode decodes each chunk and asks a tiny
detector of its own whether the picture moves; the AgentNode keeps one context line per chunk
and, at the end, asks its model what to do. The model here is a stand-in with a rule; swap in
HostedModel or OpenAIModel to make it real (see docs/getting-started.md).
"""

import argparse
import os
import subprocess
import tempfile

from PIL import ImageChops, ImageStat

from visionloop import AgentResult, ContextUpdate, DetectionResult, Graph, ToolResponse, VisionResult
from visionloop.agent import AgentNode, Tool
from visionloop.detection import DetectionNode, Detector, Query
from visionloop.media import MediaSource
from visionloop.models import Model


class MotionDetector(Detector):
    """P(movement) from how much consecutive frames differ."""

    def detect(self, clip, query):
        diffs = [
            ImageStat.Stat(ImageChops.difference(a.convert("L"), b.convert("L"))).mean[0] / 255
            for a, b in zip(clip.frames, clip.frames[1:], strict=False)
        ]
        p = min(1.0, 10 * max(diffs, default=0.0))
        return DetectionResult(
            detected=p >= query.threshold,
            probability=round(p, 4),
            label_probabilities={"movement": round(p, 4), "nothing": round(1 - p, 4)},
            targets=list(query.targets),
            answers={},
            duration_s=clip.duration_s,
            segment=clip,
        )


class RuleModel(Model):
    """A stand-in for a model: calls send_alert once if any context line has movement."""

    def chat(self, messages, *, tools=None, **kw):
        if messages[-1]["role"] == "tool":
            return "I alerted the owner.", [], {"s": 0.0}
        moving = [line for line in messages[-1]["content"].splitlines() if "movement" in line]
        if moving:
            return "", [{"id": "1", "name": "send_alert", "arguments": {"message": "Movement: " + moving[0]}}], {"s": 0}
        return "Nothing moved.", [], {"s": 0.0}


def test_video(path, seconds=12):
    """4 s of a still picture, then a moving test pattern."""
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=320x240:r=10:d=4",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=320x240:r=10:d=%d" % (seconds - 4),
            "-filter_complex",
            "[0][1]concat=n=2:v=1",
            "-pix_fmt",
            "yuv420p",
            path,
        ],
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", help="a video file (default: a generated test video)")
    args = p.parse_args()
    workdir = tempfile.mkdtemp()
    source = args.source or os.path.join(workdir, "test.mp4")
    if not args.source:
        test_video(source)

    alert = Tool(
        "send_alert",
        "Notify the owner.",
        {"type": "object", "properties": {"message": {"type": "string"}}},
        lambda a: print("ALERT  ", a["message"]) or {"delivered": True},
    )
    camera = MediaSource(source=source, realtime=False, workdir=workdir)  # a file, read as fast as it decodes
    graph = Graph(
        [
            camera,
            DetectionNode(
                Query(
                    criteria={"movement": "the picture moves", "nothing": "a still picture"},
                    targets=["movement"],
                    threshold=0.1,
                ),
                MotionDetector(),
            ),
            AgentNode(
                RuleModel(),
                "You watch a camera. Call send_alert if something moved.",
                toolset=[alert],
                events=(VisionResult, DetectionResult),
            ),  # no VisionNode: the detections are the timeline
        ]
    )
    graph.subscribe(ContextUpdate, lambda u: print("context", u.line))
    graph.subscribe(ToolResponse, lambda r: print("tool   ", r.name, "->", r.result))
    graph.subscribe(AgentResult, lambda r: print("answer ", r.text))

    camera.start()
    camera.wait()  # a file ends by itself
    graph.close()  # End: the AgentNode answers; then every node is closed (the camera's chunks are removed)
    if not args.source:
        os.remove(source)
    os.rmdir(workdir)  # empty: graph.close() removed the chunks


if __name__ == "__main__":
    main()
