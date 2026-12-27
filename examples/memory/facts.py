"""Memory with tools only: a JSON file of facts the model reads and writes itself.

    pip install visionloop   # plus ffmpeg on PATH; no GPU, API key or vector store
    python examples/memory/facts.py

No Memory class: three Tools over a JSON file (remember_fact, get_fact, list_facts), and the known
facts put into the system prompt when each session starts. In the first session the stand-in
model stores a fact; in the second it reads it back.
"""

import json
import os
import shutil
import tempfile

from common import run_session, test_video

from visionloop import DetectionResult, VisionResult
from visionloop.agent import AgentNode, Tool
from visionloop.models import Model


class FactStore:
    """Facts by key in a JSON file, as tools for an AgentNode."""

    def __init__(self, path):
        self.path = path

    def load(self):
        try:
            with open(self.path) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def save(self, facts):
        with open(self.path, "w") as f:
            json.dump(facts, f, indent=1)

    def remember_fact(self, args):
        facts = self.load()
        facts[args["key"]] = args["value"]
        self.save(facts)
        return {"stored": args["key"]}

    def get_fact(self, args):
        return {"key": args["key"], "value": self.load().get(args["key"])}

    def list_facts(self, args):
        return {"keys": sorted(self.load())}

    def tools(self):
        key = {"type": "string", "description": "A short name for the fact, e.g. front_door_visitor."}
        return [
            Tool(
                "remember_fact",
                "Store or replace a fact by key.",
                {
                    "type": "object",
                    "properties": {"key": key, "value": {"type": "string"}},
                    "required": ["key", "value"],
                },
                self.remember_fact,
            ),
            Tool(
                "get_fact",
                "Read a fact by key.",
                {"type": "object", "properties": {"key": key}, "required": ["key"]},
                self.get_fact,
            ),
            Tool("list_facts", "List the keys of every fact.", {"type": "object", "properties": {}}, self.list_facts),
        ]

    def prompt(self):
        """The known facts, for the system prompt."""
        facts = self.load()
        return "\n".join("- %s: %s" % (k, v) for k, v in sorted(facts.items())) or "(none yet)"


class RuleModel(Model):
    """A stand-in for a model: stores a fact the first time, reads it back when it's known."""

    def chat(self, messages, *, tools=None, **kw):
        last = messages[-1]
        if last["role"] == "tool":
            result = json.loads(last["content"])
            if "stored" in result:
                return "Noted for next time.", [], {"s": 0.0}
            return "Checked my notes: %s." % result["value"], [], {"s": 0.0}
        if "pattern_time" in messages[0]["content"]:  # the fact is in the system prompt
            return "", [{"id": "1", "name": "get_fact", "arguments": {"key": "pattern_time"}}], {"s": 0.0}
        return (
            "",
            [
                {
                    "id": "1",
                    "name": "remember_fact",
                    "arguments": {"key": "pattern_time", "value": "the test pattern starts at 00:04"},
                }
            ],
            {"s": 0.0},
        )


def main():
    workdir = tempfile.mkdtemp()
    try:
        video = test_video(os.path.join(workdir, "test.mp4"))
        store = FactStore(os.path.join(workdir, "facts.json"))
        for name in ("monday", "tuesday"):
            print("session", name)
            system = "You watch a camera. Known facts:\n%s" % store.prompt()
            agent = AgentNode(
                RuleModel(), system, toolset=store.tools(), events=(VisionResult, DetectionResult)
            )  # no VisionNode: the detections are the timeline
            run_session(name, video, agent, workdir)
        print("facts.json:", store.load())
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
