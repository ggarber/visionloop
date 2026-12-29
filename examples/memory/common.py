"""What both memory examples share: a test video, a motion detector, and one session's graph."""

import os
import subprocess

from PIL import ImageChops, ImageStat

from visionloop import AgentResult, ContextUpdate, DetectionResult, Graph, ToolResponse
from visionloop.detection import DetectionNode, Detector, Query
from visionloop.media import MediaSource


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


def test_video(path):
    """4 s of a still picture, then 4 s of a moving test pattern."""
    if not os.path.exists(path):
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
                "testsrc=s=320x240:r=10:d=4",
                "-filter_complex",
                "[0][1]concat=n=2:v=1",
                "-pix_fmt",
                "yuv420p",
                path,
            ],
            check=True,
        )
    return path


def run_session(name, video, agent, workdir):
    """One session: the video through a MediaSource, motion detection, then `agent` (an AgentNode)."""
    camera = MediaSource(source=video, realtime=False, workdir=workdir)
    graph = Graph(
        [
            camera,
            DetectionNode(
                MotionDetector(),
                Query(
                    criteria={"movement": "the picture moves", "nothing": "a still picture"},
                    targets=["movement"],
                    threshold=0.1,
                ),
            ),
            agent,
        ],
        name=name,
    )
    graph.subscribe(ContextUpdate, lambda u: print("  context", u.line))
    graph.subscribe(ToolResponse, lambda r: print("  tool   ", r.name, r.arguments, "->", r.result))
    graph.subscribe(AgentResult, lambda r: print("  answer ", r.text))
    camera.start()
    camera.wait()
    graph.close()
