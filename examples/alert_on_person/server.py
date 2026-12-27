"""The full loop on the server: a detector checks for a person, a model describes what happens, then
the same model decides whether to call a tool. The context lines, tool calls and answer go back to
the client.

    pip install visionloop
    python examples/alert_on_person/server.py                        # listens on ws://0.0.0.0:8765
    OPENAI_API_KEY=... python examples/alert_on_person/server.py --detector openai --model openai   # no GPU

By default it runs Laya and Qwen3.5-2B (HostedModel) in this process: on a CUDA GPU, Apple Silicon
(mps) or, slowly, the CPU. The first run downloads the models (a few GB). Use
QWEN_MODEL_ID=Qwen/Qwen3.5-0.8B on a small machine. `--detector openai` and `--model openai` use
OpenAI instead (OPENAI_API_KEY, and OPENAI_BASE_URL for another OpenAI-compatible server;
OPENAI_MODEL picks the model, default gpt-4.1-mini). The agent answers once the client stops (End).
"""

import argparse
import logging
import os

from visionloop import AgentResult, ContextUpdate, Graph, ToolResponse
from visionloop.agent import AgentNode, Tool, Toolset
from visionloop.detection import DetectionNode, LayaDetector, OpenAIDetector, Query
from visionloop.models import HostedModel, OpenAIModel
from visionloop.notify import CallbackChannel, Notifier
from visionloop.transport import TransportNode
from visionloop.vision import VisionNode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--detector", choices=("laya", "openai"), default="laya")
    p.add_argument(
        "--model",
        choices=("hosted", "openai"),
        default="hosted",
        help="the model that describes and plans (one instance serves both nodes)",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    openai_model = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
    # Credentials come from the environment (OPENAI_API_KEY, OPENAI_BASE_URL); arguments would win.
    model = (
        OpenAIModel(openai_model)
        if args.model == "openai"
        else HostedModel(os.environ.get("QWEN_MODEL_ID", "Qwen/Qwen3.5-2B"))
    )
    detector = OpenAIDetector(openai_model) if args.detector == "openai" else LayaDetector()

    # At most 2 alerts per stream, and never the same one twice.
    notifier = Notifier(
        [CallbackChannel(lambda n: print("\n*** ALERT [%s] %s\n" % (n["severity"], n["message"])))], max_per_video=2
    )
    send_alert = Tool(
        "send_alert",
        "Notify the owner about something that needs attention.",
        {
            "type": "object",
            "properties": {
                "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                "message": {"type": "string", "description": "One sentence for the owner."},
            },
            "required": ["severity", "message"],
        },
        lambda args: notifier.send(args.get("severity", "info"), args.get("message", "")),
    )

    link = TransportNode(
        "ws://%s:%d" % (args.host, args.port), server=True, send=[ContextUpdate, ToolResponse, AgentResult]
    )
    graph = Graph(
        [
            link,
            DetectionNode(
                Query(
                    criteria={"person": "a person", "nothing": "no person, an empty scene"},
                    targets=["person"],
                    threshold=0.6,
                ),
                detector,
            ),
            # The VisionNode describes the windows where a person was detected, in the background;
            # the AgentNode records each detection right away and adds the description once it's ready.
            # Each node gets one prompt (its system prompt); the user message is built from the context / the clip.
            VisionNode(
                model,
                "You describe security camera footage precisely and briefly. "
                "Describe what the people do, in at most 2 sentences.",
            ),
            AgentNode(
                model,
                "You watch a home camera. If a person did something the owner should know about, "
                "call send_alert once. Otherwise answer in one sentence without calling a tool.",
                toolset=Toolset([send_alert]),
            ),
        ],
        name="server",
    )
    graph.subscribe(ContextUpdate, lambda u: print(u.line))
    graph.subscribe(AgentResult, lambda r: print("Answer:", r.text, "| tools:", [c["name"] for c in r.tool_calls]))
    print("listening on ws://%s:%d" % (args.host, args.port), flush=True)
    link.ended.wait()
    graph.close()  # End: the agent answers, its AgentResult goes back to the client, then the link closes


if __name__ == "__main__":
    main()
