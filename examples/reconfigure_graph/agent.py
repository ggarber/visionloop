"""Reconfiguring the graph at runtime: when the scene hasn't changed, the AgentNode uses
`configure_node` (enabled with `graph_tools=True`) to throttle VisionNode to 1 chunk every 5.

    pip install visionloop
    python examples/reconfigure_graph/agent.py

By default `AgentNode(..., graph_tools=False)` cannot modify the graph. Passing `graph_tools=True`
adds `list_nodes` and `configure_node`, which can enable/disable filters or change safe node
settings and throttling.
"""

from PIL import Image

from visionloop import AgentResult, DetectionResult, Graph, MediaSegment, Node, ToolResponse, VisionResult
from visionloop.agent import AgentNode
from visionloop.detection import DetectionNode, Detector, Query
from visionloop.models import Model
from visionloop.vision import VisionNode


class AlwaysPerson(Detector):
    def detect(self, clip, query):
        return DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, clip.duration_s, segment=clip)


class StubModel(Model):
    def __init__(self):
        self.configured = False

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        return "Unchanged empty room.", {"s": 0.0}

    def chat(self, messages, *, tools=None, **kw):
        offered = {t["function"]["name"] for t in tools or []}
        if not self.configured and "configure_node" in offered:
            self.configured = True
            return (
                "",
                [
                    {
                        "id": "c1",
                        "name": "configure_node",
                        "arguments": {
                            "node": "VisionNode",
                            "throttle": "every_n",
                            "throttle_value": 5,
                        },
                    }
                ],
                {"s": 0.0},
            )
        return "Throttled VisionNode to 1 chunk every 5.", [], {"s": 0.0}


class ReconfigureOnce(Node):
    def __init__(self, agent):
        self.agent = agent
        self.done = False

    def setup(self):
        self.subscribe(VisionResult, self.on_vision)

    async def on_vision(self, _):
        if not self.done:
            self.done = True
            await self.agent.respond()


def main():
    model = StubModel()
    detect = DetectionNode(Query({"person": "person", "nothing": "nothing"}, ["person"], 0.5), AlwaysPerson())
    vision = VisionNode(model, "Describe the room.", skip_if_busy=False)
    agent = AgentNode(
        model,
        "If the image hasn't changed in a long time, throttle VisionNode to 1 chunk every 5.",
        events=(VisionResult, DetectionResult),
        graph_tools=True,
    )
    graph = Graph([detect, vision, agent, ReconfigureOnce(agent)])
    graph.subscribe(ToolResponse, lambda r: print("tool  ", r.name, "->", r.result))
    graph.subscribe(AgentResult, lambda r: print("answer", r.text))

    frame = Image.new("RGB", (32, 32), color=(128, 128, 128))
    for i in range(11):
        seg = MediaSegment(i, "realtime", i * 2.0, (i + 1) * 2.0, frames=[frame], times=[0.0])
        seg._decoded[(2.0, 32, 512)] = seg
        graph.push(seg)
    graph.close(5)
    print("vision_skipped", vision.skipped)


if __name__ == "__main__":
    main()
