"""Memory across sessions with ChromaMemory: the second run recalls the first.

    pip install visionloop        # plus ffmpeg on PATH; no GPU or API key
    python examples/memory/vector.py

Two sessions of the same 8 s test video share one ChromaMemory in a folder. In the first, the
stand-in model calls `remember` and the AgentNode stores the session (`remember_session`). In the
second, the AgentNode recalls both into its prompt (<memories>) before the model answers. The
first run downloads Chroma's embedding model (~80 MB) once.
"""

import os
import re
import shutil
import tempfile

from common import run_session, test_video

from visionloop import DetectionResult, VisionResult
from visionloop.agent import AgentNode
from visionloop.memory import ChromaMemory
from visionloop.models import Model


class RuleModel(Model):
    """A stand-in for a model: remembers what it saw, and mentions what it recalls."""

    def chat(self, messages, *, tools=None, **kw):
        prompt = messages[1]["content"]
        if messages[-1]["role"] == "tool":
            return "Noted for next time.", [], {"s": 0.0}
        recalled = re.findall(r"<memory[^>]*>(.*?)</memory>", prompt)
        if recalled:
            return "Movement again; %d memories recalled." % len(recalled), [], {"s": 0.0}
        return (
            "",
            [
                {
                    "id": "1",
                    "name": "remember",
                    "arguments": {"text": "Movement in the second half of the video means the test pattern."},
                }
            ],
            {"s": 0.0},
        )


def main():
    workdir = tempfile.mkdtemp()
    try:
        video = test_video(os.path.join(workdir, "test.mp4"))
        memory = ChromaMemory(os.path.join(workdir, "memory"), collection="front-door")
        for name in ("monday", "tuesday"):
            print("session", name, "| memories stored:", len(memory))
            agent = AgentNode(
                RuleModel(),
                "You watch a camera. Remember what matters for later.",
                memory=memory,
                recall_k=3,
                remember_session=True,
                events=(VisionResult, DetectionResult),
            )  # no VisionNode: the detections are the timeline
            run_session(name, video, agent, workdir)
            for item in agent.recalled:
                print("  recalled (score %.2f): %s" % (item.score, item.text.replace("\n", " ")[:90]))
        print("memories stored:", len(memory))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
