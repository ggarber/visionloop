"""The basic agent: the four parts of a VisionLoop agent, in their simplest form.

    transport (input) -> DetectionNode -> AgentNode -> VisionNode

- Input: a TransportNode receives the client's media segments over a WebSocket.
- Detection: a detector checks each segment for --objects (YOLO by default: OpenCV, no GPU).
- Vision: a model describes the segments where something was found.
- Agent (the LLM): keeps the timeline and, when the client stops, answers with a summary.

    pip install visionloop
    python examples/basic_agent/server.py                         # listens on ws://0.0.0.0:8765
    python examples/basic_agent/client.py --source video.mp4      # in another terminal

The model is Qwen3.5-2B in this process (HostedModel; a CUDA GPU, Apple Silicon or, slowly, the
CPU; downloaded once). --model openai uses OpenAI instead (OPENAI_API_KEY in the environment).
One model instance serves both the VisionNode and the AgentNode.
"""

import argparse
import logging

from visionloop import AgentResult, ContextUpdate, Graph
from visionloop.agent import AgentNode
from visionloop.detection import DetectionNode, Query
from visionloop.models import HostedModel, OpenAIModel
from visionloop.transport import TransportNode
from visionloop.vision import VisionNode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--objects", default="person", help="what to detect, comma-separated (COCO names for YOLO)")
    p.add_argument("--detector", choices=("yolo", "laya", "openai"), default="yolo")
    p.add_argument("--model", choices=("hosted", "openai"), default="hosted")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    objects = [o.strip() for o in args.objects.split(",") if o.strip()]

    # The model: describes the clips (VisionNode) and plans (AgentNode).
    model = OpenAIModel() if args.model == "openai" else HostedModel()

    # The detector, asked the same question for every segment.
    if args.detector == "laya":
        from visionloop.detection import LayaDetector

        detector = LayaDetector()
    elif args.detector == "openai":
        from visionloop.detection import OpenAIDetector

        detector = OpenAIDetector()
    else:
        from visionloop.detection import YoloDetector

        detector = YoloDetector()
    query = Query(criteria={**{o: o for o in objects}, "nothing": "none of them"}, targets=objects, threshold=0.5)

    # Building the graph prepares the models: the first run downloads them (Qwen3.5-2B is ~4 GB),
    # later runs only load them. Graph(..., prepare=False) would load them on first use instead.
    print("loading the models...", flush=True)
    graph = Graph(
        [
            # Input: the client's segments arrive here; the timeline and the answer go back.
            TransportNode("ws://%s:%d" % (args.host, args.port), server=True, send=[ContextUpdate, AgentResult]),
            # Detection: decodes each segment once and asks the detector.
            DetectionNode(query, detector),
            # Vision: describes the windows where something was detected, in the background (a window
            # detected while a description is in progress is skipped, with a warning); the agent adds
            # each description to its timeline, and End waits for the last one.
            VisionNode(model, "Describe what happens in the clip in one or two short sentences."),
            # Agent: one line per window in its timeline; answers at the end of the stream.
            AgentNode(
                model, "You watch a camera. When the video ends, summarize in two sentences what happened " "and when."
            ),
        ],
        name="basic-agent",
    )
    graph.subscribe(ContextUpdate, lambda u: print(u.line, flush=True))
    graph.subscribe(AgentResult, lambda r: print("\nAnswer:", r.text, flush=True))

    link = graph.nodes[0]
    print("listening on ws://%s:%d, detecting %s" % (args.host, args.port, ", ".join(objects)), flush=True)
    link.ended.wait()  # the client stopped
    graph.close()  # End: the agent answers, the answer goes back, then everything is released


if __name__ == "__main__":
    main()
