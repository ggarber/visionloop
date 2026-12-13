"""The AgentNode: keeps the context of the stream and answers once it ends, calling tools."""

import json
import logging
import time
from datetime import datetime, timezone

from ..data import AgentResult, ContextUpdate, DetectionResult, End, Error, ToolRequest, ToolResponse, VisionResult
from ..graph import Node, prepare
from .context import Context, _escape
from .tools import Tool, Toolset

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
    "<perception> line (what happens); start and end are mm:ss into the video, mode=\"batch\" windows were "
    "recorded earlier and mode=\"realtime\" ones are live. <summary> covers older windows, <error> a window "
    "that couldn't be analysed.\n"
    "<timeline>\n{context}\n</timeline>"
)
DETECTION_PROMPT_TEMPLATE = (
    "Timeline of the video, in time order. Each time window has a <detection> line (what the object "
    "detector found) and, if something was found and described, a <perception> line (what happens); start "
    "and end are mm:ss into the video, mode=\"batch\" windows were recorded earlier and mode=\"realtime\" "
    "ones are live. <summary> covers older windows, <error> a window that couldn't be analysed.\n"
    "<timeline>\n{context}\n</timeline>"
)
# Put before the <memories> block when the template has no {memories} placeholder.
MEMORIES_INTRO = "Memories from earlier sessions that may be relevant:\n"


# The events an AgentNode can turn into context lines (`events`).
EVENTS = (VisionResult, DetectionResult)


def error_text(error):
    return "could not decode this segment" if isinstance(error.exception, ValueError) else "analysis failed"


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

    def __init__(self, model, system_prompt, *, events=(VisionResult,), prompt_template=None, toolset=None,
                 context=None, max_turns=4, max_new_tokens=300, thinking=None, require_detection=True,
                 error_text=error_text, memory=None, recall_k=5, memory_tools=True, remember_session=False,
                 recall_chars=1500):
        self.events = tuple(events)
        unknown = [e for e in self.events if e not in EVENTS]
        if unknown or not self.events:
            raise ValueError("events must be some of VisionResult, DetectionResult, got %r" % (events,))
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
        self.transcript = None
        self.memory = memory
        self.recall_k = recall_k
        self.remember_session = remember_session
        self.recall_chars = recall_chars
        self.recalled = []   # the MemoryItems put in the last prompt
        if memory is not None and memory_tools:
            for tool in self._memory_tools():
                if tool.name not in self.tools:
                    self.tools.add(tool)

    def setup(self):
        if DetectionResult in self.events:
            self.subscribe(DetectionResult, self.on_detection)
        if VisionResult in self.events:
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
        self.detected = self.detected or d.detected
        await self._line(d.segment, d.short(), "detection")

    async def on_vision(self, v):
        if DetectionResult not in self.events:   # no DetectionResult to tell: the described segment counts
            self.detected = self.detected or v.detection is None or bool(v.detection.detected)
        await self._line(v.segment, v.text, "perception")

    async def on_error(self, e):
        await self._line(e.segment, self.error_text(e), "error")

    async def on_end(self, _):
        if self.require_detection and not self.detected:
            return
        result = await self.respond()
        if self.memory is not None and self.remember_session:
            self._remember_session(result)
        await self.publish(result)

    # -- memory ------------------------------------------------------------------
    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _memory_tools(self):
        def remember(args):
            text = str(args.get("text") or "").strip()
            if not text:
                return {"error": "nothing to remember: pass text"}
            return {"remembered": True, "id": self.memory.add(text, {"kind": "fact", "time": self._now()})}

        def recall(args):
            items = self.memory.search(str(args.get("query") or ""), int(args.get("k") or self.recall_k))
            return {"memories": [{"text": i.text, "score": i.score, "time": i.metadata.get("time")} for i in items]}

        return [
            Tool("remember", "Store a fact worth knowing in later sessions (one sentence).",
                 {"type": "object", "properties": {"text": {"type": "string", "description": "The fact."}},
                  "required": ["text"]}, remember),
            Tool("recall", "Search what was remembered in earlier sessions.",
                 {"type": "object", "properties": {"query": {"type": "string", "description": "What to look for."}},
                  "required": ["query"]}, recall),
        ]

    def _recall(self):
        """The <memories> block for the prompt ("" when there is nothing to recall)."""
        self.recalled = []
        if self.memory is None or self.recall_k <= 0:
            return ""
        query = self.context.text()[-self.recall_chars:]
        try:
            self.recalled = self.memory.search(query, self.recall_k) if query.strip() else []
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
        prompt = self.prompt_template.format(context=self.context.text(), memories=memories)
        if memories and "{memories}" not in self.prompt_template:
            prompt += "\n\n" + MEMORIES_INTRO + memories
        return prompt

    def _remember_session(self, result):
        timeline = self.context.text()   # the summary of compacted windows, then the recent lines
        text = "Session answer: %s\nWhat happened: %s" % (result.text, timeline)
        if len(text) > 2000:
            text = text[:2000] + " ..."
        try:
            self.memory.add(text, {"kind": "session", "time": self._now(), "graph": getattr(self.graph, "name", "")})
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
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": self._user_prompt()}]
        calls = []
        done = set()  # (name, arguments) already run: small models tend to repeat a call every turn
        summary = ""
        llm_s = tool_s = 0.0
        tokens = []
        transcript = self.transcript = [dict(m) for m in messages]
        for turn in range(self.max_turns):
            schemas = self.tools.schemas()  # every turn: the set may have changed since the last one
            content, tool_calls, stats = self.model.chat(messages, tools=schemas, max_new_tokens=self.max_new_tokens,
                                                       thinking=self.thinking)
            llm_s += stats["s"]
            tokens.append(stats)
            reply = {"role": "assistant", "turn": turn, "content": content, "stats": stats, "tool_calls": [
                {"id": tc.get("id"), "name": tc["name"], "arguments": tc["arguments"]} for tc in tool_calls or ()]}
            transcript.append(reply)
            if not tool_calls:
                summary = content
                break
            if all((tc["name"], json.dumps(tc["arguments"], sort_keys=True)) in done for tc in tool_calls):
                reply["repeated"] = True
                summary = content or "Done: the last turn only repeated tool calls already made."
                break
            messages.append({"role": "assistant", "content": content, "tool_calls": [
                {"type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                for tc in tool_calls
            ]})
            for tc in tool_calls:
                key = (tc["name"], json.dumps(tc["arguments"], sort_keys=True))
                if key in done:  # don't run it twice (e.g. notify the same person again)
                    result = {"skipped": "already called with these arguments"}
                else:
                    done.add(key)
                    await self.publish(ToolRequest(tc["id"], tc["name"], tc["arguments"]))
                    t0 = time.monotonic()
                    result = self.tools.call(tc["name"], tc["arguments"])
                    tool_s += time.monotonic() - t0
                    calls.append({"name": tc["name"], "arguments": tc["arguments"], "result": result})
                    await self.publish(ToolResponse(tc["id"], tc["name"], tc["arguments"], result))
                message = {"role": "tool", "content": json.dumps(result)}
                messages.append(message)
                transcript.append(dict(message, turn=turn, tool_call_id=tc.get("id"), name=tc["name"]))
        else:
            summary = "Stopped after %d turns." % self.max_turns

        summary = _clean(summary) or (
            "Called %s." % ", ".join(c["name"] for c in calls) if calls else "No action.")
        log.info("AgentResult (%.2fs): %s | tools=%s", time.monotonic() - started, summary, [c["name"] for c in calls])
        return AgentResult(summary, calls, {"llm_s": round(llm_s, 2), "tokens": tokens, "tools_s": round(tool_s, 2)})
