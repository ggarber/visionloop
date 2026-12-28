"""Tools that change while the agent runs. The planner always has `arm` and `disarm`; `sound_alarm`
only exists while the system is armed. Two things change the tools:

- the model itself: calling `arm` adds `sound_alarm` to the Toolset in the middle of the tool loop,
  and the loop offers it on the model's next turn (the schemas are re-read every turn);
- the outside world: --armed-after S arms the system from another thread after S seconds, as a
  schedule or a phone app would (Toolset is thread-safe).

    python examples/dynamic_tools/server.py                         # listens on ws://0.0.0.0:8765
    python examples/dynamic_tools/server.py --armed-after 10        # armed by a timer after 10 s
    python examples/dynamic_tools/server.py --llm hosted            # Qwen3.5 plans (visionloop)
    python examples/dynamic_tools/server.py --llm openai            # OpenAI plans (visionloop, OPENAI_API_KEY)

The default "rules" stand-in needs no model: if something was detected it arms the system (unless it
is armed) and then sounds the alarm. Pair it with any client, e.g. examples/alert_on_person/client.py
(YOLO on the client) or examples/print_detections/client.py; this server detects motion itself.
"""

import argparse
import os
import threading

from PIL import ImageChops, ImageStat

from visionloop import AgentResult, ContextUpdate, DetectionResult, Graph, ToolResponse, VisionResult
from visionloop.agent import AgentNode, Tool, Toolset
from visionloop.detection import DetectionNode, Detector
from visionloop.models import Model
from visionloop.transport import TransportNode

OBJ = {"type": "object", "properties": {}}


class MotionDetector(Detector):
    """P(movement) from how much consecutive frames differ: no model needed."""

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


class RulesModel(Model):
    """Stands in for a model, using only the tools it's offered on each turn: arm if something was
    seen and `sound_alarm` isn't offered yet, sound the alarm once it is."""

    def __init__(self):
        self.called = []

    def _call(self, name, arguments):
        self.called.append(name)
        return "", [{"id": "c%d" % len(self.called), "name": name, "arguments": arguments}], {"s": 0.0}

    def chat(self, messages, *, tools=None, **kw):
        offered = {t["function"]["name"] for t in tools or []}
        called = self.called
        seen = any(
            line.startswith("<detection") and "nothing detected" not in line
            for m in messages
            if m["role"] == "user"
            for line in m["content"].splitlines()
        )
        if not seen:
            return "Nothing moved.", [], {"s": 0.0}
        if "sound_alarm" in offered and "sound_alarm" not in called:
            return self._call("sound_alarm", {"reason": "movement while armed"})
        if "sound_alarm" not in offered and "arm" not in called:
            return self._call("arm", {})
        return "Done: %s." % ", ".join(called), [], {"s": 0.0}


class Alarm:
    """The armed state, and the tools it adds and removes."""

    def __init__(self):
        self.tools = Toolset(
            [
                Tool("arm", "Arm the alarm system; then sound_alarm becomes available.", OBJ, self.arm),
                Tool("disarm", "Disarm the alarm system.", OBJ, self.disarm),
            ]
        )
        self.sound = Tool(
            "sound_alarm",
            "Sound the siren. Only while armed.",
            {"type": "object", "properties": {"reason": {"type": "string"}}},
            self.sound_alarm,
        )

    def arm(self, _args=None):
        self.tools.add(self.sound, replace=True)  # visible to the model from its next turn
        print("server  ARMED      tools now:", self.tools.names(), flush=True)
        return {"armed": True}

    def disarm(self, _args=None):
        if "sound_alarm" in self.tools:
            self.tools.remove("sound_alarm")
        print("server  DISARMED   tools now:", self.tools.names(), flush=True)
        return {"armed": False}

    def sound_alarm(self, args):
        print("server  *** SIREN ***", args.get("reason", ""), flush=True)
        return {"sounded": True}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--armed-after", type=float, help="arm the system from a timer after this many seconds")
    p.add_argument("--llm", choices=("rules", "hosted", "openai"), default="rules")
    args = p.parse_args()

    if args.llm == "hosted":
        from visionloop.models import HostedModel

        model = HostedModel()
    elif args.llm == "openai":
        from visionloop.models import OpenAIModel

        model = OpenAIModel(os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"))  # key from OPENAI_API_KEY
    else:
        model = RulesModel()
    alarm = Alarm()
    if args.armed_after is not None:
        threading.Timer(args.armed_after, alarm.arm).start()

    link = TransportNode(
        "ws://%s:%d" % (args.host, args.port), server=True, send=[ContextUpdate, ToolResponse, AgentResult]
    )
    planner = AgentNode(
        model,
        "You guard a house. If something moved, make sure the alarm system is armed, then "
        "sound the alarm. If nothing moved, answer without calling a tool.",
        toolset=alarm.tools,
        events=(VisionResult, DetectionResult),
        require_detection=False,
        max_turns=4,
    )
    graph = Graph(
        [
            link,  # the client's chunks arrive here
            DetectionNode(MotionDetector(), ["movement"], threshold=0.3),
            planner,
        ],
        name="server",
    )
    graph.subscribe(ContextUpdate, lambda u: print("server  context   ", u.line, flush=True))
    graph.subscribe(ToolResponse, lambda r: print("server  tool      ", r.name, r.result, flush=True))
    graph.subscribe(AgentResult, lambda r: print("server  answer    ", r.text, flush=True))
    print("server  listening on ws://%s:%d, tools:" % (args.host, args.port), alarm.tools.names(), flush=True)
    link.ended.wait()
    graph.close()  # End: the planner runs its tool loop (tools change as it goes), then the link closes


if __name__ == "__main__":
    main()
