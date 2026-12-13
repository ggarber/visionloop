"""One agent split across two machines. This side plans: the client's detections are added to
the agent's context, and its tool calls and answer go back to the client.

    pip install visionloop
    python examples/distributed/server.py                            # listens on ws://0.0.0.0:8765

Planning: the default "rules" needs no model (it alerts when a chunk had something); --llm hosted
uses Qwen3.5 in this process (HostedModel); --llm openai uses
OpenAI (OpenAIModel; OPENAI_API_KEY, optionally OPENAI_BASE_URL
and OPENAI_MODEL). Set TRACE=1 to trace this side.
"""

import argparse
import os

from visionloop import AgentResult, ContextUpdate, DetectionResult, Graph, ToolResponse, VisionResult
from visionloop.agent import AgentNode, Tool
from visionloop.models import Model
from visionloop.transport import TransportNode


class RulesModel(Model):
    """Stands in for a model: alerts once if any context line has a detection, else answers."""

    def chat(self, messages, *, tools=None, **kw):
        if messages[-1]["role"] == "tool":
            return "Alerted the owner.", [], {"s": 0.0}
        lines = [line for line in messages[-1]["content"].splitlines()
                 if line.startswith("<detection") and "nothing detected" not in line]
        if lines:
            return "", [{"id": "c1", "name": "send_alert", "arguments": {"message": "Seen: " + lines[0]}}], {"s": 0.0}
        return "Nothing happened.", [], {"s": 0.0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--llm", choices=("rules", "hosted", "openai"), default="rules")
    args = p.parse_args()

    if args.llm == "hosted":
        from visionloop.models import HostedModel

        model = HostedModel()
    elif args.llm == "openai":
        from visionloop.models import OpenAIModel

        model = OpenAIModel(os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"))   # key from OPENAI_API_KEY
    else:
        model = RulesModel()
    alert = Tool("send_alert", "Notify the owner.", {"type": "object", "properties": {"message": {"type": "string"}}},
                 lambda a: print("server  ALERT     ", a.get("message"), flush=True) or {"delivered": True})
    link = TransportNode("ws://%s:%d" % (args.host, args.port), server=True,
                         send=[ContextUpdate, ToolResponse, AgentResult])        # results go back to the client
    planner = AgentNode(model, "You watch a camera. Call send_alert if something was detected.",
                        toolset=[alert], events=(VisionResult, DetectionResult),
                        require_detection=False)   # answer even when nothing was detected
    graph = Graph([link, planner], name="server")     # received detections reach the AgentNode's context
    print("server  listening on ws://%s:%d" % (args.host, args.port), flush=True)
    link.ended.wait()                                  # the client's End
    graph.close()                      # End: the AgentNode plans, its AgentResult is sent back, the link closes


if __name__ == "__main__":
    main()
