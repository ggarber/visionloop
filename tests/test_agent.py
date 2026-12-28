"""The AgentNode: one context line per segment, and the tool loop at the end of the stream."""

import asyncio
import threading
import time
import unittest
from typing import Annotated

from visionloop import AgentResult, DetectionResult, Graph, MediaSegment, ToolResponse, VisionResult
from visionloop.agent import AgentNode, Tool, ToolContext, ToolResult, Toolset
from visionloop.agent import tool as tool_decorator
from visionloop.agent.node import DETECTION_PROMPT_TEMPLATE, EVENTS, PROMPT_TEMPLATE
from visionloop.data import ContextUpdate
from visionloop.models import parse_tool_calls


def detection(seg, detected=True):
    return DetectionResult(
        detected, 0.9 if detected else 0.1, {"person": 0.9 if detected else 0.1}, ["person"], {}, 4.0, segment=seg
    )


class FakeModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, messages, **kw):
        self.prompts.append(messages)
        content, calls = self.replies.pop(0)
        return content, calls, {"s": 0.1}


class AgentNodeTest(unittest.TestCase):
    def run_graph(self, llm, items, tools=(), events=EVENTS):
        out = []
        node = AgentNode(llm, "system", toolset=Toolset(tools), events=events)
        g = Graph([node])
        for t in (ContextUpdate, ToolResponse, AgentResult):
            g.subscribe(t, out.append)
        for item in items:
            g.push(item)
        g.close(5)
        return node, out

    def test_lines_and_tool_loop(self):
        seen = []
        alert = Tool("send_alert", "Alert", {"type": "object"}, lambda a: seen.append(a) or {"ok": True})
        call = {"id": "c1", "name": "send_alert", "arguments": {"message": "hi"}}
        llm = FakeModel([("", [call]), ("", [call]), ("Alerted.", [])])
        s0, s1 = MediaSegment(0, "batch", 0.0, 10.0), MediaSegment(1, "realtime", 10.0, 14.0)
        d1 = detection(s1)
        node, out = self.run_graph(llm, [detection(s0, False), d1, VisionResult("A man waves.", s1, d1)], [alert])
        self.assertEqual(
            node.context.lines(),
            [
                '<detection start="00:00" end="00:10" mode="batch">nothing detected (p=0.10)</detection>',
                '<detection start="00:10" end="00:14" mode="realtime">person (p=0.90)</detection>',
                '<perception start="00:10" end="00:14" mode="realtime">A man waves.</perception>',
            ],
        )
        self.assertIn(
            '<perception start="00:10" end="00:14" mode="realtime">A man waves.</perception>',
            llm.prompts[0][1]["content"],
        )
        self.assertEqual(seen, [{"message": "hi"}])  # the repeated call isn't run again
        response = out[-1]
        self.assertEqual(
            (response.text, [c["name"] for c in response.tool_calls]),
            ("Done: the last turn only " "repeated tool calls already made.", ["send_alert"]),
        )
        self.assertEqual(sum(isinstance(o, ToolResponse) for o in out), 1)

    def test_one_prompt_the_user_message_comes_from_the_context(self):
        llm = FakeModel([("Nothing to do.", [])])
        s0 = MediaSegment(0, "batch", 0.0, 10.0)
        node, _ = self.run_graph(llm, [detection(s0)])
        system, user = llm.prompts[0]
        self.assertEqual(system, {"role": "system", "content": "system"})  # exactly the one prompt
        self.assertEqual(user["content"], DETECTION_PROMPT_TEMPLATE.format(context=node.context.text()))
        self.assertIn(
            '<timeline>\n<detection start="00:00" end="00:10" mode="batch">person (p=0.90)</detection>\n' "</timeline>",
            user["content"],
        )
        self.assertNotIn("system", user["content"])

    def test_default_events_are_vision_only(self):
        llm = FakeModel([("Nothing to do.", [])])
        s0, s1 = MediaSegment(0, "batch", 0.0, 10.0), MediaSegment(1, "batch", 10.0, 20.0)
        d1 = detection(s1)
        node, out = self.run_graph(
            llm, [detection(s0, False), d1, VisionResult("A man waves.", s1, d1)], events=(VisionResult,)
        )
        self.assertEqual(
            node.context.lines(), ['<perception start="00:10" end="00:20" mode="batch">A man waves.</perception>']
        )
        self.assertEqual(llm.prompts[0][1]["content"], PROMPT_TEMPLATE.format(context=node.context.text()))
        self.assertEqual(out[-1].text, "Nothing to do.")  # the described segment counts as a detection
        self.assertEqual(AgentNode(None, "s").events, (VisionResult,))

    def test_vision_only_needs_a_detected_vision_result_to_answer(self):
        s0 = MediaSegment(0, "batch", 0.0, 10.0)
        _, out = self.run_graph(FakeModel([]), [detection(s0)], events=(VisionResult,))
        self.assertFalse(any(isinstance(o, AgentResult) for o in out))
        _, out = self.run_graph(FakeModel([("Ok.", [])]), [VisionResult("A cat.", s0)], events=(VisionResult,))
        self.assertEqual(out[-1].text, "Ok.")

    def test_detection_only_events(self):
        s0 = MediaSegment(0, "batch", 0.0, 10.0)
        d0 = detection(s0)
        node, _ = self.run_graph(
            FakeModel([("Ok.", [])]), [d0, VisionResult("A man waves.", s0, d0)], events=(DetectionResult,)
        )
        self.assertEqual(
            node.context.lines(), ['<detection start="00:00" end="00:10" mode="batch">person (p=0.90)</detection>']
        )

    def test_events_must_be_vision_or_detection(self):
        for events in ((), (AgentResult,), ("vision",)):
            with self.assertRaises(ValueError):
                AgentNode(None, "s", events=events)

    def test_custom_prompt_template(self):
        llm = FakeModel([("Nothing to do.", [])])
        node = AgentNode(llm, "system", prompt_template="Log:\n{context}\nAct.", events=EVENTS)
        g = Graph([node])
        g.push(detection(MediaSegment(0, "batch", 0.0, 10.0)))
        g.close(5)
        self.assertEqual(llm.prompts[0][1]["content"], "Log:\n%s\nAct." % node.context.text())

    def test_transcript_has_every_message_and_reply(self):
        alert = Tool("send_alert", "Alert", {"type": "object"}, lambda a: {"ok": True})
        call = {"id": "c1", "name": "send_alert", "arguments": {"message": "hi"}}
        llm = FakeModel([("Alerting.", [call]), ("Alerted.", [])])
        s0 = MediaSegment(0, "batch", 0.0, 10.0)
        node, _ = self.run_graph(llm, [detection(s0)], [alert])
        t = node.transcript
        self.assertEqual(
            [(m["role"], m.get("turn")) for m in t],
            [("system", None), ("user", None), ("assistant", 0), ("tool", 0), ("assistant", 1)],
        )
        self.assertEqual(t[0]["content"], "system")
        self.assertEqual(t[1]["content"], llm.prompts[0][1]["content"])
        self.assertEqual(t[2]["content"], "Alerting.")
        self.assertEqual(t[2]["tool_calls"], [{"id": "c1", "name": "send_alert", "arguments": {"message": "hi"}}])
        self.assertEqual((t[3]["name"], t[3]["tool_call_id"], t[3]["content"]), ("send_alert", "c1", '{"ok": true}'))
        self.assertEqual((t[4]["content"], t[4]["tool_calls"]), ("Alerted.", []))
        # the model got the same conversation, without the transcript's extra fields
        self.assertEqual([m["role"] for m in llm.prompts[1]], ["system", "user", "assistant", "tool"])
        self.assertNotIn("turn", llm.prompts[1][3])

    def test_transcript_marks_a_reply_that_only_repeats_calls(self):
        call = {"id": "c1", "name": "send_alert", "arguments": {}}
        alert = Tool("send_alert", "Alert", {"type": "object"}, lambda a: {"ok": True})
        node, _ = self.run_graph(
            FakeModel([("", [call]), ("", [call])]), [detection(MediaSegment(0, "batch", 0.0, 10.0))], [alert]
        )
        self.assertTrue(node.transcript[-1]["repeated"])
        self.assertEqual(sum(m["role"] == "tool" for m in node.transcript), 1)

    def test_no_response_without_detection(self):
        node, out = self.run_graph(FakeModel([]), [detection(MediaSegment(0, "batch", 0.0, 10.0), False)])
        self.assertFalse(any(isinstance(o, AgentResult) for o in out))


class ParseToolCallsTest(unittest.TestCase):
    def test_qwen_xml_calls(self):
        text = (
            "Someone is at the door.\n<tool_call>\n<function=send_alert>\n<parameter=severity>\nwarning\n"
            "</parameter>\n<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>"
        )
        content, calls = parse_tool_calls(text)
        self.assertEqual(content, "Someone is at the door.")
        self.assertEqual(
            [(c["name"], c["arguments"]) for c in calls], [("send_alert", {"severity": "warning", "count": 2})]
        )


def tool(name, fn=lambda a: {"ok": True}):
    return Tool(name, "Tool " + name, {"type": "object"}, fn)


class ToolsetTest(unittest.TestCase):
    def test_add_remove_update(self):
        ts = Toolset([tool("a")])
        ts.add(tool("b"))
        self.assertEqual(ts.names(), ["a", "b"])
        with self.assertRaises(ValueError):
            ts.add(tool("a"))  # same name
        ts.add(tool("a", lambda a: "new"), replace=True)
        self.assertEqual(ts.call("a", {}), "new")
        ts.update("b", description="Better")
        self.assertEqual(ts.get("b").description, "Better")
        ts.update("b", name="c")  # rename keeps the order
        self.assertEqual(ts.names(), ["a", "c"])
        self.assertIsNotNone(ts.remove("a"))
        self.assertIsNone(ts.remove("a"))
        self.assertEqual(ts.call("a", {}), {"error": "unknown tool a"})
        with self.assertRaises(KeyError):
            ts.update("zzz", description="x")
        with self.assertRaises(ValueError):
            Toolset([tool("x"), tool("x")])  # duplicates aren't silently dropped

    def test_snapshot_does_not_change_the_set(self):
        ts = Toolset([tool("a")])
        ts.tools.pop("a")
        self.assertIn("a", ts)


class DynamicToolsTest(unittest.TestCase):
    """Tools given to the node's constructor, then changed while it runs."""

    class ScriptedModel:
        def __init__(self, replies):
            self.replies, self.offered = list(replies), []

        def chat(self, messages, tools=None, **kw):
            self.offered.append(sorted(t["function"]["name"] for t in tools))
            content, calls = self.replies.pop(0)
            return content, calls, {"s": 0.0}

    def run_node(self, node):
        g = Graph([node])
        out = []
        g.subscribe(AgentResult, out.append)
        seg = MediaSegment(0, "batch", 0.0, 10.0)
        d = detection(seg)
        g.push(d)
        g.push(VisionResult("A man waves.", seg, d))
        g.close(5)
        return out[-1]

    def test_constructor_accepts_a_list_and_keeps_a_given_toolset(self):
        empty = Toolset()
        self.assertIs(AgentNode(self.ScriptedModel([]), "s", toolset=empty).tools, empty)
        node = AgentNode(self.ScriptedModel([]), "s", toolset=[tool("a")])
        self.assertEqual(node.tools.names(), ["a"])
        self.assertIs(node.toolset, node.tools)

    def test_tool_added_by_a_tool_is_offered_on_the_next_turn(self):
        node = AgentNode(None, "s", toolset=[])

        def unlock(_):
            node.tools.add(tool("open_gate"))
            node.tools.remove("unlock")
            return {"unlocked": True}

        node.tools.add(tool("unlock", unlock))
        node.model = self.ScriptedModel(
            [
                ("", [{"id": "1", "name": "unlock", "arguments": {}}]),
                ("", [{"id": "2", "name": "open_gate", "arguments": {}}]),
                ("Done.", []),
            ]
        )
        response = self.run_node(node)
        self.assertEqual(node.model.offered, [["unlock"], ["open_gate"], ["open_gate"]])
        self.assertEqual([c["name"] for c in response.tool_calls], ["unlock", "open_gate"])

    def test_changed_from_another_thread_before_the_step_runs(self):
        node = AgentNode(self.ScriptedModel([("Nothing to do.", [])]), "s", toolset=[tool("a")])
        t = threading.Thread(target=lambda: (node.tools.add(tool("b")), node.tools.update("a", description="A2")))
        t.start()
        t.join()
        self.run_node(node)
        self.assertEqual(node.model.offered, [["a", "b"]])
        self.assertEqual(node.tools.get("a").description, "A2")


if __name__ == "__main__":
    unittest.main()


class RunOnTest(unittest.TestCase):
    """Qwen ran past the end of its turn and invented the next ones (a session on 2026-11-27): only
    the tool calls of its own turn may run."""

    RUN_ON = (
        "<tool_call>\n<function=list_sessions>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_session>\n<parameter=session_id>\nsession_1\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n"
        '[{"session_id": "session_1"}]\n</tool_response><|im_end|>\n<|im_start|>assistant\n'
        "<tool_call>\n<function=send_alert>\n<parameter=severity>\nwarning\n</parameter>\n"
        "</function>\n</tool_call>"
    )

    def test_tool_calls_after_the_turn_are_ignored(self):
        from visionloop.models import parse_tool_calls

        content, calls = parse_tool_calls(self.RUN_ON)
        self.assertEqual([c["name"] for c in calls], ["list_sessions", "get_session"])
        self.assertEqual(calls[1]["arguments"], {"session_id": "session_1"})

    def test_also_without_special_tokens(self):
        # decoded with skip_special_tokens: the invented turns start with "user" / "assistant" lines
        from visionloop.models import parse_tool_calls

        text = self.RUN_ON.replace("<|im_end|>", "").replace("<|im_start|>", "")
        self.assertEqual([c["name"] for c in parse_tool_calls(text)[1]], ["list_sessions", "get_session"])

    def test_own_turn_keeps_a_normal_answer(self):
        from visionloop.models import own_turn

        self.assertEqual(own_turn("Nothing to do: no shoes were left out."), "Nothing to do: no shoes were left out.")
        self.assertEqual(own_turn("Done.<|im_end|>\n<|im_start|>user\nmore"), "Done.")


class UpgradedToolsTest(unittest.TestCase):
    def _run_node(self, node):
        g = Graph([node])
        out = []
        g.subscribe(AgentResult, out.append)
        seg = MediaSegment(0, "batch", 0.0, 10.0)
        d = detection(seg)
        g.push(d)
        g.push(VisionResult("A man waves.", seg, d))
        g.close(5)
        return out[-1]

    def test_async_parallel_and_timeout_tools(self):
        async def slow_ok(args):
            await asyncio.sleep(0.05)
            return {"ok": args["v"]}

        async def too_slow(args):
            await asyncio.sleep(0.5)
            return {"ok": True}

        t1 = Tool("a", "A", {"type": "object"}, slow_ok)
        t2 = Tool("b", "B", {"type": "object"}, slow_ok)
        t3 = Tool("c", "C", {"type": "object"}, too_slow, timeout_secs=0.05)
        llm = FakeModel(
            [
                (
                    "",
                    [
                        {"id": "c1", "name": "a", "arguments": {"v": 1}},
                        {"id": "c2", "name": "b", "arguments": {"v": 2}},
                        {"id": "c3", "name": "c", "arguments": {}},
                    ],
                ),
                ("Done.", []),
            ]
        )
        node = AgentNode(llm, "s", toolset=[t1, t2, t3])
        t0 = time.monotonic()
        res = self._run_node(node)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.35)
        self.assertEqual(res.tool_calls[0]["result"], {"ok": 1})
        self.assertEqual(res.tool_calls[1]["result"], {"ok": 2})
        self.assertIn("timed out", res.tool_calls[2]["result"]["error"])

    def test_tool_call_ids_in_messages_and_auto_generated(self):
        t = Tool("ping", "Ping", {"type": "object"}, lambda a: {"pong": True})
        llm = FakeModel(
            [
                ("", [{"name": "ping", "arguments": {}}]),
                ("Ok.", []),
            ]
        )
        node = AgentNode(llm, "s", toolset=[t])
        self._run_node(node)
        assistant_msg = llm.prompts[1][2]
        tool_msg = llm.prompts[1][3]
        cid = assistant_msg["tool_calls"][0]["id"]
        self.assertTrue(cid.startswith("call_"))
        self.assertEqual(tool_msg["role"], "tool")
        self.assertEqual(tool_msg["tool_call_id"], cid)
        self.assertEqual(tool_msg["name"], "ping")

    def test_decorator_schema_validation_and_hidden_context(self):
        seen_ctx = []

        @tool_decorator(phases=("observing",))
        def mark_event(label: Annotated[str, "Event label"], ctx: ToolContext, count: int = 1):
            """Record an event.

            Args:
                count: How many times.
            """
            seen_ctx.append((ctx.node is not None, ctx.turn, label, count))
            return {"marked": label, "count": count}

        schema = mark_event.schema()["function"]
        self.assertEqual(schema["name"], "mark_event")
        self.assertEqual(schema["description"], "Record an event.")
        self.assertNotIn("ctx", schema["parameters"]["properties"])
        self.assertEqual(schema["parameters"]["required"], ["label"])
        self.assertEqual(schema["parameters"]["properties"]["count"]["description"], "How many times.")

        ts = Toolset([mark_event])
        err = ts.call("mark_event", {"label": "person", "count": "not_an_int"})
        self.assertIn("error", err)

        llm = FakeModel(
            [
                ("", [{"id": "1", "name": "mark_event", "arguments": {"label": "person", "count": 2}}]),
                ("Done.", []),
            ]
        )
        node = AgentNode(llm, "s", toolset=ts, phase="observing")
        self._run_node(node)
        self.assertEqual(seen_ctx, [(True, 0, "person", 2)])

    def test_silent_tools_stop_loop_without_extra_llm_turn(self):
        @tool_decorator(silent=True)
        def no_action(reason: str):
            """Do nothing."""
            return {"reason": reason}

        llm = FakeModel(
            [
                ("Nothing important.", [{"id": "1", "name": "no_action", "arguments": {"reason": "quiet"}}]),
                ("Should not be called", []),
            ]
        )
        node = AgentNode(llm, "s", toolset=[no_action])
        res = self._run_node(node)
        self.assertEqual(len(llm.prompts), 1)
        self.assertEqual(res.text, "Nothing important.")
        self.assertEqual(res.tool_calls[0]["result"], {"reason": "quiet"})

    def test_tool_result_run_llm_false_and_mixed_turn(self):
        def dynamic_silent(args):
            return ToolResult({"saved": True}, run_llm=False)

        def loud(args):
            return {"loud": True}

        llm1 = FakeModel(
            [
                ("Saved.", [{"id": "1", "name": "save", "arguments": {}}]),
                ("Should not run", []),
            ]
        )
        res1 = self._run_node(AgentNode(llm1, "s", toolset=[Tool("save", "Save", {"type": "object"}, dynamic_silent)]))
        self.assertEqual(len(llm1.prompts), 1)
        self.assertEqual(res1.tool_calls[0]["result"], {"saved": True})

        llm2 = FakeModel(
            [
                ("", [{"id": "1", "name": "save", "arguments": {}}, {"id": "2", "name": "loud", "arguments": {}}]),
                ("Final.", []),
            ]
        )
        res2 = self._run_node(
            AgentNode(
                llm2,
                "s",
                toolset=[
                    Tool("save", "Save", {"type": "object"}, dynamic_silent),
                    Tool("loud", "Loud", {"type": "object"}, loud),
                ],
            )
        )
        self.assertEqual(len(llm2.prompts), 2)
        self.assertEqual(res2.text, "Final.")

    def test_phase_scoped_toolsets(self):
        @tool_decorator(phases=("observing",))
        def start_alert(ctx: ToolContext):
            """Enter acting phase."""
            ctx.node.phase = "acting"
            return {"phase": "acting"}

        @tool_decorator(phases=("acting",))
        def send_alert():
            """Send alert."""
            return {"sent": True}

        @tool_decorator
        def always():
            """Always available."""
            return {"ok": True}

        offered = []

        class PhaseModel:
            def __init__(self, replies):
                self.replies = list(replies)

            def chat(self, messages, tools=None, **kw):
                offered.append(sorted(t["function"]["name"] for t in tools or []))
                c, tc = self.replies.pop(0)
                return c, tc, {"s": 0.0}

        llm = PhaseModel(
            [
                ("", [{"id": "1", "name": "start_alert", "arguments": {}}]),
                ("", [{"id": "2", "name": "send_alert", "arguments": {}}]),
                ("Done.", []),
            ]
        )
        node = AgentNode(llm, "s", toolset=[start_alert, send_alert, always], phase="observing")
        self._run_node(node)
        self.assertEqual(
            offered,
            [
                ["always", "start_alert"],
                ["always", "send_alert"],
                ["always", "send_alert"],
            ],
        )


class GraphReconfigureToolsTest(unittest.TestCase):
    def test_graph_tools_disabled_by_default(self):
        node = AgentNode(FakeModel([]), "system")
        self.assertNotIn("configure_node", node.tools)
        self.assertNotIn("list_nodes", node.tools)

    def test_agent_throttles_vision_node_every_5_when_image_unchanged(self):
        from PIL import Image

        from visionloop.detection import DetectionNode, Detector, Query
        from visionloop.utils import EveryN
        from visionloop.vision import VisionNode

        class AlwaysDetected(Detector):
            def detect(self, clip, query):
                return DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, clip.duration_s, segment=clip)

        class StubVisionModel:
            def __init__(self):
                self.described = []

            def describe(self, frames, fps, system, prompt, max_new_tokens=200):
                self.described.append(len(self.described))
                return "Unchanged empty hallway.", {"s": 0.0}

        class ThrottleAgentModel:
            def __init__(self):
                self.calls = 0

            def chat(self, messages, *, tools=None, **kw):
                self.calls += 1
                if self.calls == 1:
                    return (
                        "",
                        [
                            {
                                "id": "g1",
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

        vision_model = StubVisionModel()
        detect = DetectionNode(Query({"person": "person", "nothing": "nothing"}, ["person"], 0.5), AlwaysDetected())
        vision = VisionNode(vision_model, "Describe.", skip_if_busy=False)
        agent = AgentNode(
            ThrottleAgentModel(), "Save resources when the image hasn't changed.", events=EVENTS, graph_tools=True
        )

        class ReconfigureOnFirstVision(visionloop_Node := __import__("visionloop").Node):
            def __init__(self):
                self.ran = False

            def setup(self):
                self.subscribe(VisionResult, self.on_v)

            async def on_v(self, v):
                if not self.ran:
                    self.ran = True
                    await agent.respond()

        g = Graph([detect, vision, agent, ReconfigureOnFirstVision()])
        frame = Image.new("RGB", (16, 16), color=(128, 128, 128))

        def decoded_seg(i):
            seg = MediaSegment(i, "realtime", i * 2.0, (i + 1) * 2.0, frames=[frame], times=[0.0])
            seg._decoded[(2.0, 32, 512)] = seg
            return seg

        # First chunk triggers VisionNode + AgentNode reconfiguration to EveryN(5)
        g.push(decoded_seg(0))
        # Wait briefly for the first VisionResult + respond() before pushing the next 10 chunks
        for _ in range(100):
            if isinstance(vision.throttle, EveryN):
                break
            time.sleep(0.01)
        self.assertIsInstance(vision.throttle, EveryN)
        self.assertEqual(vision.throttle.n, 5)

        for i in range(1, 11):
            g.push(decoded_seg(i))
        g.close(5)

        # After switching to EveryN(5), 10 chunks -> 2 described (chunks 1 and 6), 8 skipped
        self.assertEqual(len(vision_model.described), 3)  # seg0 + 2 of the 10 subsequent chunks
        self.assertEqual(vision.skipped, 8)

    def test_enable_disable_filters_and_safe_settings(self):
        from PIL import Image

        from visionloop.detection import DetectionNode, Detector, Query
        from visionloop.vision import VisionNode

        class CountingDetector(Detector):
            def __init__(self):
                self.count = 0

            def detect(self, clip, query):
                self.count += 1
                return DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, clip.duration_s, segment=clip)

        class StubVision:
            def describe(self, frames, fps, system, prompt, max_new_tokens=200):
                return "ok", {"s": 0.0}

        detector = CountingDetector()
        detect = DetectionNode(Query({"person": "person", "nothing": "nothing"}, ["person"], 0.5), detector)
        vision = VisionNode(StubVision(), "Describe.")
        agent = AgentNode(FakeModel([]), "s", graph_tools=True)
        g = Graph([detect, vision, agent])

        # list_nodes works and configure_node disables DetectionNode filter
        ctx = ToolContext(node=agent)
        listed = agent.tools.call("list_nodes", {}, context=ctx)
        self.assertEqual([n["name"] for n in listed["nodes"]], ["DetectionNode", "VisionNode", "AgentNode"])

        res = agent.tools.call(
            "configure_node",
            {
                "node": "DetectionNode",
                "enabled": False,
                "settings": {"threshold": 0.8},
            },
            context=ctx,
        )
        self.assertFalse(res["enabled"])
        self.assertEqual(detect.query.threshold, 0.8)

        frame = Image.new("RGB", (8, 8))
        g.push(MediaSegment(0, "realtime", 0.0, 2.0, frames=[frame], times=[0.0]))
        g.close(5)
        self.assertEqual(detector.count, 0)  # skipped while disabled

        # Unsafe settings or targeting AgentNode are rejected
        err1 = agent.tools.call("configure_node", {"node": "AgentNode", "enabled": False}, context=ctx)
        self.assertIn("error", err1)
        err2 = agent.tools.call("configure_node", {"node": "VisionNode", "settings": {"model": "hack"}}, context=ctx)
        self.assertIn("error", err2)


class TriggerTest(unittest.TestCase):
    def _run(self, agent, items):
        out = []
        g = Graph([agent])
        g.subscribe(AgentResult, out.append)
        for item in items:
            g.push(item)
        g.close(5)
        return out

    def test_validation(self):
        with self.assertRaises(ValueError):
            AgentNode(None, "s", trigger="invalid")
        with self.assertRaises(ValueError):
            AgentNode(None, "s", trigger_mode="xor")

    def test_trigger_detection_even_with_vision_only_events(self):
        s0 = MediaSegment(0, "batch", 0.0, 4.0)
        self.assertEqual(self._run(AgentNode(FakeModel([]), "s", trigger=DetectionResult), [VisionResult("x", s0)]), [])
        self.assertEqual(self._run(AgentNode(FakeModel([]), "s", trigger=DetectionResult), [detection(s0, False)]), [])
        out = self._run(AgentNode(FakeModel([("Hit.", [])]), "s", trigger=DetectionResult), [detection(s0, True)])
        self.assertEqual([r.text for r in out], ["Hit."])

    def test_trigger_vision_even_with_detection_events(self):
        s0 = MediaSegment(0, "batch", 0.0, 4.0)
        d0 = detection(s0, True)
        self.assertEqual(self._run(AgentNode(FakeModel([]), "s", events=EVENTS, trigger=VisionResult), [d0]), [])
        out = self._run(
            AgentNode(FakeModel([("Seen.", [])]), "s", events=EVENTS, trigger=VisionResult),
            [d0, VisionResult("A person.", s0, d0)],
        )
        self.assertEqual([r.text for r in out], ["Seen."])

    def test_trigger_both_detection_and_vision(self):
        s0 = MediaSegment(0, "batch", 0.0, 4.0)
        d0 = detection(s0, True)
        v0 = VisionResult("A person.", s0, d0)
        self.assertEqual(
            self._run(
                AgentNode(
                    FakeModel([]), "s", events=EVENTS, trigger=(DetectionResult, VisionResult), trigger_mode="all"
                ),
                [d0],
            ),
            [],
        )
        self.assertEqual(
            self._run(
                AgentNode(
                    FakeModel([]), "s", events=EVENTS, trigger=(DetectionResult, VisionResult), trigger_mode="all"
                ),
                [v0],
            ),
            [],
        )
        out = self._run(
            AgentNode(
                FakeModel([("Both.", [])]),
                "s",
                events=EVENTS,
                trigger=(DetectionResult, VisionResult),
                trigger_mode="all",
            ),
            [d0, v0],
        )
        self.assertEqual([r.text for r in out], ["Both."])

    def test_two_vision_nodes_context_and_selective_trigger(self):
        from PIL import Image

        from visionloop.models import Model
        from visionloop.utils import EveryN
        from visionloop.vision import VisionNode

        class TagVisionModel(Model):
            def __init__(self, tag):
                self.tag = tag

            def describe(self, frames, fps, system, prompt, max_new_tokens=200):
                return self.tag, {"prompt": 1, "new": 1, "s": 0.0}

        class AnswerModel(Model):
            def __init__(self):
                self.prompts = []

            def chat(self, messages, **kw):
                self.prompts.append(messages[-1]["content"])
                return "Done.", [], {"s": 0.0}

        def make_seg(i):
            return MediaSegment(
                i,
                "realtime",
                i * 4.0,
                (i + 1) * 4.0,
                frames=[Image.new("RGB", (8, 8))],
                times=[0.0],
                duration_s=4.0,
                fps=1.0,
            )

        # Only v1 triggers, while both v1 and v2 populate context
        v1 = VisionNode(TagVisionModel("front-cam"), "Describe.", skip_if_busy=False)
        v2 = VisionNode(TagVisionModel("side-cam"), "Describe.", skip_if_busy=False)
        v1.enabled = False
        llm1 = AnswerModel()
        g1 = Graph([v1, v2, AgentNode(llm1, "Watch.", trigger=v1)])
        res1 = []
        g1.subscribe(AgentResult, res1.append)
        g1.push(detection(make_seg(0)))
        g1.close(5)
        self.assertEqual(res1, [])  # v2 ran and populated context, but v1 didn't trigger

        # Now both v1b (only_detected=True) and v2b (only_detected=False) populate context;
        # only v1b triggers, and AgentNode sees both in context
        v1b = VisionNode(TagVisionModel("front-cam"), "Describe.", skip_if_busy=False, only_detected=True)
        v2b = VisionNode(
            TagVisionModel("side-cam"), "Describe.", skip_if_busy=False, only_detected=False, throttle=EveryN(2)
        )
        llm2 = AnswerModel()
        g2 = Graph([v1b, v2b, AgentNode(llm2, "Watch.", trigger=v1b)])
        res2 = []
        g2.subscribe(AgentResult, res2.append)
        g2.push(detection(make_seg(0), False))  # described only by v2b
        g2.push(detection(make_seg(1), True))  # described by v1b (v2b throttled by EveryN(2))
        g2.close(5)
        self.assertEqual([r.text for r in res2], ["Done."])
        self.assertIn("front-cam", llm2.prompts[0])
        self.assertIn("side-cam", llm2.prompts[0])

        # Requiring both v1 and v2 (trigger_mode="all")
        v1c = VisionNode(TagVisionModel("front-cam"), "Describe.", skip_if_busy=False)
        v2c = VisionNode(TagVisionModel("side-cam"), "Describe.", skip_if_busy=False)
        v2c.enabled = False
        llm3 = AnswerModel()
        g3 = Graph([v1c, v2c, AgentNode(llm3, "Watch.", trigger=(v1c, v2c), trigger_mode="all")])
        res3 = []
        g3.subscribe(AgentResult, res3.append)
        g3.push(detection(make_seg(0)))
        g3.close(5)
        self.assertEqual(res3, [])
