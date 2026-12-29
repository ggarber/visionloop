"""The agent decides what the vision model looks for: the AgentNode has a tool that changes the
VisionNode's system prompt while the stream runs.

    transport (input) -> DetectionNode -> AgentNode -> PlanOnDetection -> VisionNode
                                             |  set_vision_focus(...)       ^
                                             +------------------------------+

- The VisionNode starts with a generic prompt ("describe what happens").
- When the detector finds something, PlanOnDetection (a node of this example) asks the agent to
  plan right away instead of waiting for the end of the stream. The agent can call
  `set_vision_focus(instructions)`, which replaces the VisionNode's system prompt. The VisionNode
  reads its prompt when a window arrives, so the new focus applies from this window on
  (PlanOnDetection comes before the VisionNode in the graph, so even to the window that triggered
  it). The description itself runs in the background; a window detected while one is in progress
  isn't described (the VisionNode logs a warning).
- At the end of the stream the agent answers with a summary, as usual.

    pip install visionloop
    python examples/adaptive_vision/server.py                     # Qwen3.5-2B in this process
    python examples/adaptive_vision/server.py --model rules       # no GPU: a stand-in model
    python examples/adaptive_vision/client.py --source video.mp4  # in another terminal

--model openai uses OpenAI (OPENAI_API_KEY). --model rules needs no model: its "agent" sets a
focus the first time a person shows up, and its "vision" just repeats the focus it was given, so
you can see the prompt change.
"""

import argparse
import logging

from visionloop import AgentResult, ContextUpdate, DetectionResult, Graph, Node, ToolResponse, VisionResult
from visionloop.agent import AgentNode, Tool
from visionloop.detection import DetectionNode, Query, YoloDetector
from visionloop.models import HostedModel, Model, OpenAIModel
from visionloop.transport import TransportNode
from visionloop.utils import MinInterval
from visionloop.vision import VisionNode

BASE_VISION_PROMPT = "You describe short clips from a home camera factually, in one or two sentences."
DEFAULT_FOCUS = "Describe what happens."

AGENT_PROMPT = (
    "You watch a home camera. A vision model describes the clips; you decide what it should pay "
    "attention to. When something new appears (for example a person, a car or a package), call "
    "set_vision_focus with short instructions for the vision model, such as what to describe about "
    "it (clothing, what they carry, what they do, a license plate). Only change the focus when it "
    "helps. When the video ends, summarize what happened in two sentences."
)


class PlanOnDetection(Node):
    """Asks the agent to plan as soon as something is detected (at most every `min_interval_s`),
    so its tools can act during the stream. Put it after the AgentNode (which records the
    detection first) and before the VisionNode (so a new focus applies to this window too)."""

    def __init__(self, agent, min_interval_s=10.0):
        self.agent = agent
        self.throttle = MinInterval(min_interval_s)  # visionloop.utils

    def setup(self):
        self.subscribe(DetectionResult, self.on_detection)

    async def on_detection(self, d):
        if d.detected and self.throttle.acquire(d.segment):
            await self.agent.respond()


class RulesModel(Model):
    """Stands in for a model, for runs without a GPU or a key. As the agent: sets a focus the first
    time the timeline shows a person, otherwise answers. As the vision model: repeats its focus."""

    def __init__(self):
        self.focused = False

    def chat(self, messages, *, tools=None, **kw):
        timeline = messages[-1]["content"] if messages[-1]["role"] == "user" else ""
        offered = {t["function"]["name"] for t in tools or []}
        if "person" in timeline and not self.focused and "set_vision_focus" in offered:
            self.focused = True
            return (
                "",
                [
                    {
                        "id": "f1",
                        "name": "set_vision_focus",
                        "arguments": {"instructions": "A person is here: describe their clothing and what they carry."},
                    }
                ],
                {"s": 0.0},
            )
        return "Done.", [], {"s": 0.0}

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        focus = system.split("\n\n", 1)[-1]
        return "(%d frames; the vision model was asked: %s)" % (len(frames), focus), {"s": 0.0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model", choices=("hosted", "openai", "rules"), default="hosted")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    model = {"hosted": HostedModel, "openai": OpenAIModel, "rules": RulesModel}[args.model]()
    vision = VisionNode(model, BASE_VISION_PROMPT + "\n\n" + DEFAULT_FOCUS)

    def set_vision_focus(arguments):
        """The tool: the agent's instructions become the VisionNode's system prompt."""
        focus = str(arguments.get("instructions", "")).strip() or DEFAULT_FOCUS
        vision.system_prompt = BASE_VISION_PROMPT + "\n\n" + focus
        print("vision focus  ->", focus, flush=True)
        return {"focus": focus}

    focus_tool = Tool(
        "set_vision_focus",
        "Change what the vision model describes in the next clips.",
        {
            "type": "object",
            "properties": {
                "instructions": {
                    "type": "string",
                    "description": "Short instructions for the vision model: what to describe.",
                }
            },
            "required": ["instructions"],
        },
        set_vision_focus,
    )
    agent = AgentNode(
        model, AGENT_PROMPT, toolset=[focus_tool], events=(VisionResult, DetectionResult)
    )  # it plans on detections: they go in its context

    link = TransportNode(
        "ws://%s:%d" % (args.host, args.port), server=True, send=[ContextUpdate, ToolResponse, AgentResult]
    )
    query = Query(
        criteria={"person": "a person", "car": "a car", "nothing": "neither"}, targets=["person", "car"], threshold=0.5
    )
    graph = Graph(
        [
            link,  # input: the client's segments
            DetectionNode(YoloDetector(), query),  # detection on every segment
            agent,  # the timeline, the tool, the answer
            PlanOnDetection(agent),  # plan during the stream, on a detection
            vision,  # describes with the agent's current focus
        ],
        name="adaptive-vision",
    )
    graph.subscribe(ContextUpdate, lambda u: print(u.line, flush=True))
    graph.subscribe(AgentResult, lambda r: print("agent         ->", r.text, flush=True))
    print("listening on ws://%s:%d" % (args.host, args.port), flush=True)
    link.ended.wait()
    graph.close()


if __name__ == "__main__":
    main()
