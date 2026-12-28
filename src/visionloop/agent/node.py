"""The AgentNode: keeps the context of the stream and answers once it ends, calling tools."""

import asyncio
import dataclasses
import inspect
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any

from ..data import AgentResult, ContextUpdate, DetectionResult, End, Error, ToolRequest, ToolResponse, VisionResult
from ..graph import Node, prepare
from ..utils import EveryN, MinInterval, SkipIfBusy
from .context import Context, _escape
from .tools import Tool, ToolContext, ToolResult, Toolset, tool

log = logging.getLogger(__name__)


def _clean(text):
    """The final answer without tool-call markup the model wrote as text (a half-formed
    <function=...> call, sometimes after a made-up "user" turn)."""
    for marker in ("<tool_call>", "<function="):
        text = text.split(marker, 1)[0]
    lines = [line for line in text.strip().splitlines() if line.strip() not in ("user", "assistant")]
    return "\n".join(lines).strip()


# The user message the AgentNode sends by default: the timeline (the context's tagged lines), with a short
# description of the tags. The system prompt is the one prompt you write; this part comes from the context.
# PROMPT_TEMPLATE is for the default events (VisionResult only), DETECTION_PROMPT_TEMPLATE for an AgentNode
# that also gets DetectionResult.
PROMPT_TEMPLATE = (
    "Timeline of the video, in time order. Each time window where something was found and described has a "
    '<perception> line (what happens); start and end are mm:ss into the video, mode="batch" windows were '
    'recorded earlier and mode="realtime" ones are live. <summary> covers older windows, <error> a window '
    "that couldn't be analysed.\n"
    "<timeline>\n{context}\n</timeline>"
)
DETECTION_PROMPT_TEMPLATE = (
    "Timeline of the video, in time order. Each time window has a <detection> line (what the object "
    "detector found) and, if something was found and described, a <perception> line (what happens); start "
    'and end are mm:ss into the video, mode="batch" windows were recorded earlier and mode="realtime" '
    "ones are live. <summary> covers older windows, <error> a window that couldn't be analysed.\n"
    "<timeline>\n{context}\n</timeline>"
)
# Put before the <memories> block when the template has no {memories} placeholder.
MEMORIES_INTRO = "Memories from earlier sessions that may be relevant:\n"


# The events an AgentNode can turn into context lines (`events`).
EVENTS = (VisionResult, DetectionResult)


def error_text(error):
    return "could not decode this segment" if isinstance(error.exception, ValueError) else "analysis failed"


def _node_info(node):
    info = {"name": node.name or type(node).__name__, "type": type(node).__name__, "enabled": bool(node.enabled)}
    if hasattr(node, "throttle"):
        info["throttle"] = repr(node.throttle)
    if hasattr(node, "only_detected"):
        info["only_detected"] = node.only_detected
    if hasattr(node, "max_frames"):
        info["max_frames"] = node.max_frames
    if hasattr(node, "max_new_tokens"):
        info["max_new_tokens"] = node.max_new_tokens
    if hasattr(node, "query") and hasattr(node.query, "threshold"):
        info["threshold"] = node.query.threshold
    if hasattr(node, "opts") and isinstance(node.opts, dict):
        info["opts"] = dict(node.opts)
    return info


def _find_node(graph, name):
    target = str(name).strip()
    for n in graph.nodes:
        if n.name == target or type(n).__name__ == target:
            return n
    low = target.lower()
    for n in graph.nodes:
        if (n.name or "").lower() == low or type(n).__name__.lower() == low:
            return n
    return None


def _apply_throttle(target, mode, value):
    if not hasattr(target, "throttle"):
        raise ValueError("%s does not support throttling" % (target.name or type(target).__name__))
    kind = str(mode).strip().lower()
    if kind == "every_n":
        n = int(value if value is not None else 1)
        if n < 1:
            raise ValueError("every_n requires throttle_value >= 1")
        target.throttle = EveryN(n)
    elif kind == "min_interval":
        secs = float(value if value is not None else 1.0)
        if secs < 0:
            raise ValueError("min_interval requires throttle_value >= 0")
        target.throttle = MinInterval(secs)
    elif kind == "skip_if_busy":
        target.throttle = SkipIfBusy()
    elif kind in ("none", "off"):
        target.throttle = None
    else:
        raise ValueError("unknown throttle %r (use every_n, min_interval, skip_if_busy, or none)" % mode)


def _apply_setting(target, key, value):
    type_name = type(target).__name__
    if type_name == "VisionNode":
        if key in ("only_detected",):
            setattr(target, key, bool(value))
        elif key in ("max_frames", "max_px"):
            setattr(target, key, int(value))
        elif key == "overlap_s":
            target.overlap_s = max(0.0, float(value))
        elif key == "system_prompt":
            target.system_prompt = str(value)
        elif key == "max_new_tokens":
            target.max_new_tokens = int(value) if not isinstance(value, dict) else value
        else:
            raise ValueError("setting %r cannot be changed on %s" % (key, type_name))
    elif type_name == "DetectionNode":
        if key == "threshold":
            target.query = dataclasses.replace(target.query, threshold=float(value))
        elif key == "fps":
            target.opts["fps"] = float(value)
        elif key in ("max_count", "max_px"):
            target.opts[key] = int(value)
        else:
            raise ValueError("setting %r cannot be changed on %s" % (key, type_name))
    else:
        raise ValueError("setting %r cannot be changed on %s" % (key, type_name))


def graph_tools():
    """Tools that let an AgentNode inspect and reconfigure other nodes in its Graph (enable or
    disable filters, change throttling, or adjust safe node settings). Not enabled by default."""

    @tool
    def list_nodes(ctx: ToolContext):
        """List the nodes in the current graph with their enabled state, throttle, and settings."""
        if ctx.node is None or getattr(ctx.node, "graph", None) is None:
            return {"error": "node is not attached to a graph"}
        return {"nodes": [_node_info(n) for n in ctx.node.graph.nodes]}

    @tool
    def configure_node(
        node: Annotated[str, "Target node name or type, e.g. 'VisionNode' or 'DetectionNode'."],
        enabled: Annotated[bool | None, "Enable (True) or disable (False) this node/filter."] = None,
        throttle: Annotated[str | None, "VisionNode throttle: every_n, min_interval, skip_if_busy, or none."] = None,
        throttle_value: Annotated[float | None, "N for every_n, or seconds for min_interval."] = None,
        settings: Annotated[dict[str, Any] | None, "Settings dict (e.g. {'threshold': 0.7})."] = None,
        ctx: ToolContext = None,
    ):
        """Reconfigure a node in the graph: enable/disable a filter, change throttling, or update settings."""
        if ctx.node is None or getattr(ctx.node, "graph", None) is None:
            return {"error": "node is not attached to a graph"}
        target = _find_node(ctx.node.graph, node)
        if target is None:
            return {
                "error": "unknown node %r" % node,
                "available": [n.name or type(n).__name__ for n in ctx.node.graph.nodes],
            }
        if target is ctx.node or isinstance(target, AgentNode):
            return {"error": "cannot reconfigure AgentNode"}
        updated = {}
        if enabled is not None:
            target.enabled = bool(enabled)
            updated["enabled"] = target.enabled
        if throttle is not None:
            _apply_throttle(target, throttle, throttle_value)
            updated["throttle"] = repr(target.throttle)
        if settings:
            for k, v in settings.items():
                _apply_setting(target, k, v)
                updated[k] = v
        out = {"node": target.name or type(target).__name__, "enabled": bool(target.enabled), "updated": updated}
        if hasattr(target, "throttle"):
            out["throttle"] = repr(target.throttle)
        return out

    return [list_nodes, configure_node]


class AgentNode(Node):
    """Adds context lines per segment for the events it processes, and what went wrong
    (`error_text`, always). Publishes ContextUpdate for each.

    Events: `events` is the event types it turns into context lines, among VisionResult and
    DetectionResult. By default only VisionResult: a <perception> line per described segment.
    With `events=(VisionResult, DetectionResult)` every segment also gets a <detection> line (what
    the detector found, also "nothing detected"), as an AgentNode without a VisionNode needs.
    The default `prompt_template` follows: PROMPT_TEMPLATE for VisionResult only, else
    DETECTION_PROMPT_TEMPLATE.

    Prompts: one, `system_prompt`, which says what the agent is for and what to do. Like Pipecat's
    LLM step (one `system_instruction`; the conversation comes from the context), the user message
    is built from the context: `prompt_template` (keyword-only, advanced; default: see Events)
    filled with {context}, the timeline's tagged lines, and {memories} (see Memory).

    On End it runs the tool loop once: the system message, then the user message; each tool call
    is published as ToolRequest and ToolResponse (awaited, so subscribers see each one as it
    happens), and the final answer as AgentResult. The handlers and `respond()` are coroutines; the
    model and the tools are called synchronously. With `require_detection` (the default) it only
    answers when some segment had a detection: a DetectionResult with `detected`, or (VisionResult
    only) a VisionResult, whose `detection`, if it has one, was `detected`.

    Tools: `toolset` is a Toolset or an iterable of Tools (or None). The set is `node.tools` and can
    be changed at any time, from any thread, with node.tools.add / remove / update / clear: the tool
    loop reads it at every turn, so a change made while it runs (even by one of its tools) is
    offered to the model on its next turn. A tool removed mid-loop answers {"error": "unknown tool"}.

    Transcript: `node.transcript` is the conversation of the last tool loop, every message sent to
    the model and every reply, in order (None until the loop runs; filled as it goes, so it holds
    what happened up to a failure too). Each entry is a dict:
      {"role": "system" | "user", "content"}
      {"role": "assistant", "turn", "content", "tool_calls": [{id, name, arguments}], "stats",
       "repeated"?}  the model's raw reply; "repeated": True when it only repeated calls already
                     made, so the loop stopped without running them
      {"role": "tool", "turn", "tool_call_id", "name", "content"}  the result as sent (JSON text)
    Together with `context.history()` (every context line, also those compacted since) it is the
    whole session as the planner saw it.

    Memory: `memory` is a visionloop.memory.Memory (e.g. ChromaMemory) kept across sessions, or None.
      - Recall: before the tool loop it searches the memory with the timeline (its last
        `recall_chars` characters) and puts the `recall_k` best items in the user message as a
        <memories> block: where the template has {memories}, else after the timeline (with
        MEMORIES_INTRO before it).
      - Tools (`memory_tools`): `remember(text)` stores a fact, `recall(query)` searches. They're
        added to `tools` unless a tool of that name is there already.
      - `remember_session`: once it has answered, it stores one item for the session (its answer
        and the timeline: its summary and recent lines, cut at 2,000 characters) with metadata
        {kind: "session", time, graph}.
    Without a memory, nothing of this happens."""

    def __init__(
        self,
        model,
        system_prompt,
        *,
        events=(VisionResult,),
        prompt_template=None,
        toolset=None,
        context=None,
        max_turns=4,
        max_new_tokens=300,
        thinking=None,
        require_detection=True,
        trigger=None,
        trigger_mode="any",
        error_text=error_text,
        memory=None,
        recall_k=5,
        memory_tools=True,
        remember_session=False,
        recall_chars=1500,
        score_threshold=None,
        memory_namespace=None,
        phase=None,
        kv=None,
        graph_tools=False,
    ):
        self.events = tuple(events)
        unknown = [e for e in self.events if e not in EVENTS]
        if unknown or not self.events:
            raise ValueError("events must be some of VisionResult, DetectionResult, got %r" % (events,))
        if trigger_mode not in ("any", "all"):
            raise ValueError("trigger_mode must be 'any' or 'all', got %r" % (trigger_mode,))
        self.trigger_mode = trigger_mode
        if trigger is None or trigger is False:
            self.trigger = trigger
        else:
            items = trigger if isinstance(trigger, (tuple, list, set)) else (trigger,)
            for item in items:
                if item not in EVENTS and not isinstance(item, Node):
                    raise ValueError(
                        "trigger entries must be DetectionResult, VisionResult, or a VisionNode, got %r" % (item,)
                    )
            self.trigger = tuple(items)
        self.model = model
        self.system_prompt = system_prompt
        if prompt_template is None:
            prompt_template = DETECTION_PROMPT_TEMPLATE if DetectionResult in self.events else PROMPT_TEMPLATE
        self.prompt_template = prompt_template
        self.tools = Toolset.of(toolset)
        self.context = context if context is not None else Context()
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        self.require_detection = require_detection
        self.error_text = error_text
        self.detected = False
        self._triggers = ()
        self._seen_triggers = set()
        self.transcript = None
        self.memory = memory
        self.recall_k = recall_k
        self.remember_session = remember_session
        self.recall_chars = recall_chars
        self.score_threshold = score_threshold
        self.memory_namespace = memory_namespace
        self.phase = phase
        self.kv = kv
        self.recalled = []  # the MemoryItems put in the last prompt
        if memory is not None and memory_tools:
            for t in self._memory_tools():
                if t.name not in self.tools:
                    self.tools.add(t)
        if graph_tools:
            for t in globals()["graph_tools"]():
                if t.name not in self.tools:
                    self.tools.add(t)

    def _resolve_triggers(self):
        if not self.require_detection or self.trigger is False:
            return ()
        if self.trigger is not None:
            return self.trigger
        nodes = self.graph.nodes if self.graph is not None else ()
        from ..detection.node import DetectionNode
        from ..vision.node import VisionNode

        if any(isinstance(n, VisionNode) for n in nodes):
            return (VisionResult,)
        if any(isinstance(n, DetectionNode) for n in nodes) or DetectionResult in self.events:
            return (DetectionResult,)
        return (VisionResult,)

    def setup(self):
        self._triggers = self._resolve_triggers()
        need_detection = DetectionResult in self.events or DetectionResult in self._triggers
        need_vision = VisionResult in self.events or any(
            t is VisionResult or isinstance(t, Node) for t in self._triggers
        )
        if need_detection:
            self.subscribe(DetectionResult, self.on_detection)
        if need_vision:
            self.subscribe(VisionResult, self.on_vision)
        self.subscribe(Error, self.on_error)
        self.subscribe(End, self.on_end)

    def prepare(self):
        """The model, and the memory if there is one, download and load now (Graph(..., prepare=True))."""
        prepare(self.model, self.memory)

    async def _line(self, segment, text, kind):
        if segment is not None:
            await self.publish(ContextUpdate(self.context.add(segment, text, kind), segment))

    async def on_detection(self, d):
        if d.detected:
            self.detected = True
            self._seen_triggers.add(DetectionResult)
            if d.source is not None:
                self._seen_triggers.add(d.source)
        if DetectionResult in self.events:
            await self._line(d.segment, d.short(), "detection")

    async def on_vision(self, v):
        counts = True if self.trigger is not None else (v.detection is None or bool(v.detection.detected))
        if counts:
            self._seen_triggers.add(VisionResult)
            if v.source is not None:
                self._seen_triggers.add(v.source)
            if DetectionResult not in self.events:  # no DetectionResult to tell: the described segment counts
                self.detected = self.detected or v.detection is None or bool(v.detection.detected)
        if VisionResult in self.events:
            await self._line(v.segment, v.text, "perception")

    async def on_error(self, e):
        await self._line(e.segment, self.error_text(e), "error")

    def _should_run(self):
        if not self.require_detection or self.trigger is False or not self._triggers:
            return True
        if self.trigger_mode == "all":
            return all(t in self._seen_triggers for t in self._triggers)
        return any(t in self._seen_triggers for t in self._triggers)

    async def on_end(self, _):
        if not self._should_run():
            return
        result = await self.respond()
        if self.memory is not None and self.remember_session:
            await asyncio.to_thread(self._remember_session, result)
        await self.publish(result)

    # -- memory ------------------------------------------------------------------
    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _memory_add(self, text, metadata):
        sig = inspect.signature(self.memory.add)
        if "namespace" in sig.parameters and self.memory_namespace is not None:
            return self.memory.add(text, metadata, namespace=self.memory_namespace)
        return self.memory.add(text, metadata)

    def _memory_search(self, query, k):
        sig = inspect.signature(self.memory.search)
        kwargs = {}
        if "min_score" in sig.parameters and self.score_threshold is not None:
            kwargs["min_score"] = self.score_threshold
        if "namespace" in sig.parameters and self.memory_namespace is not None:
            kwargs["namespace"] = self.memory_namespace
        items = self.memory.search(query, k, **kwargs)
        if self.score_threshold is not None:
            items = [i for i in items if i.score >= self.score_threshold]
        return items

    def _memory_tools(self):
        def remember(args):
            text = str(args.get("text") or "").strip()
            if not text:
                return {"error": "nothing to remember: pass text"}
            return {"remembered": True, "id": self._memory_add(text, {"kind": "fact", "time": self._now()})}

        def recall(args):
            items = self._memory_search(str(args.get("query") or ""), int(args.get("k") or self.recall_k))
            return {"memories": [{"text": i.text, "score": i.score, "time": i.metadata.get("time")} for i in items]}

        return [
            Tool(
                "remember",
                "Store a fact worth knowing in later sessions (one sentence).",
                {
                    "type": "object",
                    "properties": {"text": {"type": "string", "description": "The fact."}},
                    "required": ["text"],
                },
                remember,
            ),
            Tool(
                "recall",
                "Search what was remembered in earlier sessions.",
                {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "What to look for."}},
                    "required": ["query"],
                },
                recall,
            ),
        ]

    def _recall(self):
        """The <memories> block for the prompt ("" when there is nothing to recall)."""
        self.recalled = []
        if self.memory is None or self.recall_k <= 0:
            return ""
        query = self.context.plain_text()[-self.recall_chars :]
        try:
            self.recalled = self._memory_search(query, self.recall_k) if query.strip() else []
        except Exception:
            log.exception("Memory search failed; answering without memories")
        if not self.recalled:
            return ""
        lines = []
        for item in self.recalled:
            when = item.metadata.get("time")
            attrs = (' time="%s"' % _escape(when)) if when else ""
            lines.append("<memory%s>%s</memory>" % (attrs, _escape(item.text)))
        return "<memories>\n%s\n</memories>" % "\n".join(lines)

    def _user_prompt(self):
        memories = self._recall()
        return self._format_user_prompt(memories)

    def _format_user_prompt(self, memories):
        prompt = self.prompt_template.format(context=self.context.text(), memories=memories)
        if memories and "{memories}" not in self.prompt_template:
            prompt += "\n\n" + MEMORIES_INTRO + memories
        return prompt

    async def _user_prompt_async(self):
        memories = await asyncio.to_thread(self._recall)
        return self._format_user_prompt(memories)

    def _remember_session(self, result):
        timeline = self.context.text()  # the summary of compacted windows, then the recent lines
        text = "Session answer: %s\nWhat happened: %s" % (result.text, timeline)
        if len(text) > 2000:
            text = text[:2000] + " ..."
        try:
            self._memory_add(text, {"kind": "session", "time": self._now(), "graph": getattr(self.graph, "name", "")})
        except Exception:
            log.exception("Could not remember the session")

    @property
    def toolset(self):
        """The same Toolset as `tools` (the name used before tools could change at runtime)."""
        return self.tools

    async def respond(self):
        """The tool loop (a coroutine, run on the graph's loop): each ToolRequest and ToolResponse
        is dispatched as it happens; returns the AgentResult."""
        started = time.monotonic()
        user_prompt = await self._user_prompt_async()
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user_prompt}]
        calls = []
        done = set()  # (name, arguments) already run: small models tend to repeat a call every turn
        summary = ""
        llm_s = tool_s = 0.0
        tokens = []
        transcript = self.transcript = [dict(m) for m in messages]
        for turn in range(self.max_turns):
            schemas = self.tools.schemas(phase=self.phase)  # every turn: the set or phase may have changed
            content, tool_calls, stats = self.model.chat(
                messages, tools=schemas, max_new_tokens=self.max_new_tokens, thinking=self.thinking
            )
            llm_s += stats["s"]
            tokens.append(stats)
            call_ids = [tc.get("id") or ("call_" + uuid.uuid4().hex[:8]) for tc in tool_calls or ()]
            reply = {
                "role": "assistant",
                "turn": turn,
                "content": content,
                "stats": stats,
                "tool_calls": [
                    {"id": cid, "name": tc["name"], "arguments": tc["arguments"]}
                    for tc, cid in zip(tool_calls or (), call_ids, strict=True)
                ],
            }
            transcript.append(reply)
            if not tool_calls:
                summary = content
                break
            if all((tc["name"], json.dumps(tc["arguments"], sort_keys=True)) in done for tc in tool_calls):
                reply["repeated"] = True
                summary = content or "Done: the last turn only repeated tool calls already made."
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {"id": cid, "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                        for tc, cid in zip(tool_calls, call_ids, strict=True)
                    ],
                }
            )
            pending_indices = []
            coros = []
            raw_results = [None] * len(tool_calls)
            for idx, (tc, cid) in enumerate(zip(tool_calls, call_ids, strict=True)):
                key = (tc["name"], json.dumps(tc["arguments"], sort_keys=True))
                if key in done:  # don't run it twice (e.g. notify the same person again)
                    raw_results[idx] = ("skipped", {"skipped": "already called with these arguments"})
                else:
                    done.add(key)
                    await self.publish(ToolRequest(cid, tc["name"], tc["arguments"]))
                    ctx = ToolContext(node=self, tool_call_id=cid, turn=turn)
                    pending_indices.append(idx)
                    coros.append(self.tools.acall(tc["name"], tc["arguments"], context=ctx))
            if coros:
                t0 = time.monotonic()
                gathered = await asyncio.gather(*coros)
                tool_s += time.monotonic() - t0
                for idx, res in zip(pending_indices, gathered, strict=True):
                    raw_results[idx] = ("ran", res)
            continue_llm = False
            for tc, cid, (kind, raw) in zip(tool_calls, call_ids, raw_results, strict=True):
                if kind == "skipped":
                    result = raw
                    continue_llm = True
                else:
                    if isinstance(raw, ToolResult):
                        result = raw.data
                        wants_llm = bool(raw.run_llm)
                    else:
                        result = raw
                        t = self.tools.get(tc["name"])
                        wants_llm = not (t.silent if t is not None else False)
                    if wants_llm:
                        continue_llm = True
                    calls.append({"name": tc["name"], "arguments": tc["arguments"], "result": result})
                    await self.publish(ToolResponse(cid, tc["name"], tc["arguments"], result))
                message = {"role": "tool", "tool_call_id": cid, "name": tc["name"], "content": json.dumps(result)}
                messages.append(message)
                transcript.append(dict(message, turn=turn))
            if pending_indices and not continue_llm:
                summary = content
                break
        else:
            summary = "Stopped after %d turns." % self.max_turns

        summary = _clean(summary) or ("Called %s." % ", ".join(c["name"] for c in calls) if calls else "No action.")
        log.info("AgentResult (%.2fs): %s | tools=%s", time.monotonic() - started, summary, [c["name"] for c in calls])
        return AgentResult(summary, calls, {"llm_s": round(llm_s, 2), "tokens": tokens, "tools_s": round(tool_s, 2)})
