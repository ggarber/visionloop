# AgentNode

The `AgentNode` is the planner. It keeps the [context](#context) of the stream, one tagged line per kind of observation and window, and when the stream ends it asks its [model](models.md) what to do, calling [tools](#tools). With a [memory](memory.md) it also remembers across sessions.

```python
from visionloop.agent import AgentNode, Tool
from visionloop.models import HostedModel

alert = Tool("send_alert", "Notify the owner.", {"type": "object", "properties": {"message": {"type": "string"}}},
             lambda args: {"sent": True})
AgentNode(HostedModel(), "You watch a camera. Call send_alert if a person is there.", toolset=[alert])
```

`AgentNode(model, system_prompt, *, events=(VisionResult,), toolset=None, context=None, max_turns=4, max_new_tokens=300, thinking=None, require_detection=True, trigger=None, trigger_mode="any", memory=None, recall_k=5, memory_tools=True, remember_session=False, recall_chars=1500, score_threshold=None, memory_namespace=None, phase=None, kv=None, graph_tools=False, error_text=..., prompt_template=None)`

- **One prompt.** `system_prompt` is the only prompt you write: what the agent is for, what to do and when to call which tool. It follows Pipecat's approach to its LLM step: one system instruction, and the conversation comes from the context. The user message is built from the [context](#context): the timeline inside `<timeline>`, after a short description of the tags, then the [memories](memory.md) when memory is on:

        Timeline of the video, in time order. Each time window where something was found (...)
        <timeline>
        <perception start="00:00" end="00:04" mode="realtime">A man in a red coat rings the bell.</perception>
        </timeline>

- It **keeps the context**. For each described segment it adds a `<perception>` line once the `VisionResult` arrives, or an `<error>` line if something went wrong. It publishes a `ContextUpdate` for each change.
- **`events`** says which results become context lines: `(VisionResult,)` by default, or `(VisionResult, DetectionResult)` to also add a `<detection>` line for every segment (what the detector found, also "nothing detected"), before its `<perception>` line. An AgentNode without a `VisionNode` needs `DetectionResult` in `events`, or its timeline stays empty. The default prompt template follows `events` (`PROMPT_TEMPLATE`, or `DETECTION_PROMPT_TEMPLATE` with detections). `<error>` lines are always added.
- On **`End`** (published by the graph when the stream ends, see [Concepts](concepts.md#lifecycle)) it runs the **tool loop** once:
    1. The system message (the system prompt) and the user message (the timeline) go to `model.chat(...)`.
    2. Each tool call is published as `ToolRequest`, run concurrently with `asyncio.gather` (supporting sync and `async` tools, plus `timeout_secs`), and published as `ToolResponse`; the result goes back to the model with matching `tool_call_id` fields.
    3. If all executed tools in a turn are silent (`Tool(..., silent=True)` or returning `ToolResult(data, run_llm=False)`), the loop stops without an extra LLM turn.
    4. Otherwise this repeats for up to `max_turns`. The final answer is published as a `AgentResult` with its tool calls and stats.
- A call already made with the same arguments isn't run again. Small models tend to repeat a call every turn.
- With `require_detection` (the default), `trigger` controls what starts the agent loop on `End`: `DetectionResult`, `VisionResult`, a specific `VisionNode` (so multiple `VisionNode` instances can all populate context while only selected one(s) trigger the loop), or a tuple of them with `trigger_mode="any"` (default) or `"all"` (require all). By default (`trigger=None`), it triggers on any `VisionResult` when a `VisionNode` is in the graph, and on `DetectionResult` otherwise.
- `thinking` is passed to the model on every turn (`None`: the model's default).
- `memory`, `recall_k`, `memory_tools`, `remember_session`: what it keeps across sessions, see [Memory](memory.md).

!!! note "Advanced: the user message's template"
    The user message is `prompt_template` filled with `{context}` (the context's tagged lines) and `{memories}` (the `<memories>` block, or nothing; without the placeholder it goes after the timeline). The default is `PROMPT_TEMPLATE` in `visionloop.agent.node`. Change it only to describe the timeline differently, e.g. `prompt_template="Log:\n{context}"`; instructions belong in the system prompt.

## Context

`Context(summarize=None, compact_at=30, keep_recent=10, *, background_compact=False)` is what the segments of a stream produced, as lines of text in media-time order. Each window gets one line per kind of observation, marked with an XML tag that carries its time range (mm:ss into the stream) and mode. The tags let the model tell what the detector found from what the vision model described:

```
<detection start="00:00" end="00:10" mode="batch">person (p=0.93)</detection>
<perception start="00:00" end="00:10" mode="batch">One person in a dark jacket walks to the door ...</perception>
<detection start="00:10" end="00:20" mode="batch">nothing detected (p=0.08)</detection>
<error start="00:24" end="00:28" mode="realtime">could not decode this segment</error>
```

- **Kinds:** `add(segment, text, kind)` sets one kind of a window: `detection`, `perception`, `error`, or the default `observation`. It replaces that kind's earlier text and keeps the window's other kinds.
- **Order:** a window's lines always come in the same order: detection, perception, error, observation.
- **Escaping:** text is put on one line and `<`, `>` and `&` are escaped, so whatever a model wrote can't open or close a tag.
- **Your own:** pass a `Context` as `context=` to set compaction, or to read it from outside (`context.lines()`, `context.text()`).

**Compaction** keeps a long stream's context small. When `compact_at` windows have piled up, the newest `keep_recent` stay as they are and the older ones are folded, with the previous summary, into one summary line by `summarize(previous, lines)`:

```
<summary start="00:00" end="01:20">One adult in a purple hoodie sat at the table the whole time ...</summary>
```

`llm_summarizer(model, system_prompt, max_new_tokens=200)` builds that function from a [model](models.md) (one short `generate` call, thinking off), usually the AgentNode's own. If a summary fails, the lines are kept and the next segment retries; nothing is lost. Pass `background_compact=True` to run compaction in a daemon thread so `add()` never stalls the caller (or `await context.acompact()`). `context.plain_text()` returns the lines with XML tags stripped.

### Transcript and history

Two cheap, always-on records show the whole session as the planner saw it, for logging or storing:

- `node.transcript` is the conversation of the last tool loop: every message sent to the model and every reply, in order. It is `None` until the loop runs, and fills as the loop goes, so after a failure it holds what happened up to it.

    | Entry | Fields |
    | --- | --- |
    | system and user prompts | `role` (`system` or `user`), `content` |
    | a reply of the model | `role: "assistant"`, `turn`, `content` (raw, before cleaning), `tool_calls` `[{id, name, arguments}]`, `stats`; `repeated: True` when it only repeated calls already made, so the loop stopped without running them |
    | a tool result | `role: "tool"`, `turn`, `tool_call_id`, `name`, `content` (the result as sent, JSON text) |

- `context.history()` is everything the `Context` ever held, uncompacted, in the order it happened: `{"type": "line", "window", "start_s", "end_s", "text"}` per window (its latest lines, kept after they were folded into a summary) and `{"type": "compaction", "windows", "summary", "start_s", "end_s", "error"}` per compaction (if it failed, `summary` is `None` and `error` says why). It costs one short string per window.

```python
node = AgentNode(model, "You watch a door.", toolset=tools,
                 context=Context(llm_summarizer(model, "Summarize these observations."), compact_at=30))
...  # run the graph
for m in node.transcript:
    print(m["role"], m.get("name") or "", m["content"][:80])
for e in node.context.history():
    print(e["text"] if e["type"] == "line" else "-- compacted %s: %s" % (e["windows"], e["summary"]))
```

## Tools

A tool is a function (sync or `async`) the model can call with JSON arguments. Use `@tool` to derive the JSON Schema from type hints and docstrings and validate arguments with Pydantic, or `Tool(...)` directly for dynamic/remote tools:

```python
from typing import Annotated
from visionloop.agent import Tool, ToolContext, ToolResult, tool

@tool(timeout_secs=5.0, phases=("acting",))
async def send_alert(message: Annotated[str, "Alert text"], ctx: ToolContext):
    """Notify the owner about something that needs attention."""
    return ToolResult({"sent": True, "turn": ctx.turn}, run_llm=False)

alert = Tool(
    name="send_alert",
    description="Notify the owner about something that needs attention.",
    parameters={"type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"]},          # JSON Schema of the arguments
    fn=lambda args: {"sent": True},                # gets the arguments dict, returns JSON-serializable data
)
```

- **Hidden context (`ToolContext`):** a parameter annotated `ToolContext` (or a second positional parameter on `Tool(..., fn)`) is injected at runtime (`ctx.node`, `ctx.tool_call_id`, `ctx.turn`, `ctx.state`) and excluded from `Tool.schema()`.
- **Silent / terminal tools:** set `silent=True` on `@tool` / `Tool`, or return `ToolResult(data, run_llm=False)` to skip the follow-up LLM turn.
- **Phases:** set `phases=("acting",)` on tools and `node.phase = "observing"` (or `"acting"`) on `AgentNode`. `Toolset.schemas(phase=node.phase)` filters the tools offered on each turn.

If `fn` raises or times out (`timeout_secs`), the model gets `{"error": "..."}` and can react to it.

### Giving tools to the node

Pass a list of `Tool` objects, or a `Toolset`, to the constructor:

```python
node = AgentNode(model, "You watch a camera.", toolset=[alert])
# or: toolset = Toolset([alert]); node = AgentNode(model, "...", toolset=toolset)
```

A `Toolset` you pass is used as is, not copied. Changes you make to it later are seen by the node. `node.tools` is the set.

### Changing tools at any time

The set can be changed **at any point**: before the stream starts, while it runs, from another thread, or from **inside a tool** while the node's tool loop is running. The loop reads the set at every turn, so a change is offered to the model on its next turn.

```python
node.tools.add(Tool("open_gate", "Open the garden gate.", {"type": "object"}, open_gate))
node.tools.add(new_alert, replace=True)                 # same name: replace it
node.tools.update("send_alert", description="Only for intruders.")   # atomic; can also rename
node.tools.remove("open_gate")
node.tools.clear()
```

| method | does |
|---|---|
| `add(tool, replace=False)` | adds a tool; a name already in the set raises `ValueError` unless `replace` |
| `remove(name)` | removes it and returns it, or `None` |
| `update(name, **fields)` | changes `description`, `parameters`, `fn`, `timeout_secs`, `silent`, `phases` or `name`, atomically (readers see the old tool or the new one); `KeyError` if missing |
| `clear()` | removes every tool |
| `get(name)`, `names()`, `name in set`, `len(set)`, `iter(set)` | reading |
| `tools` | a snapshot `{name: Tool}`; changing it doesn't change the set |
| `schemas()`, `call(name, arguments)` | what the node uses |

`Toolset` is thread-safe. Tools run outside its lock, so a tool can change the set without deadlocking. A tool removed while the loop runs answers `{"error": "unknown tool <name>"}` if the model still calls it.

### Example: a tool that unlocks another

```python
node = AgentNode(model, "You guard the garden.", toolset=[])

def check_badge(args):
    if args.get("badge") == "1234":
        node.tools.add(Tool("open_gate", "Open the gate.", {"type": "object"}, open_gate))
        node.tools.remove("check_badge")
        return {"valid": True}
    return {"valid": False}

node.tools.add(Tool("check_badge", "Check a badge number.",
                    {"type": "object", "properties": {"badge": {"type": "string"}}}, check_badge))
```

The model is offered `check_badge` first. After a valid badge, its next turn offers `open_gate` instead.

### Graph reconfiguration tools (`graph_tools=True`)

By default (`graph_tools=False`), an `AgentNode` has no tools to modify the graph. Pass `graph_tools=True` (or add `graph_tools()` from `visionloop.agent`) to expose two safe tools:

- `list_nodes()`: inspects nodes in the graph (`name`, `type`, `enabled`, `throttle`, and settings).
- `configure_node(node, enabled=..., throttle=..., throttle_value=..., settings=...)`: enables/disables a node filter (`enabled=False`), switches `VisionNode` throttling (`every_n`, `min_interval`, `skip_if_busy`, `none`), or updates allowlisted settings (`threshold`, `fps`, `max_count`, `max_px`, `only_detected`, `max_frames`, `max_new_tokens`, `overlap_s`, `system_prompt`). Cannot reconfigure `AgentNode` itself.

See [`examples/reconfigure_graph/agent.py`](https://github.com/ggarber/visionloop/blob/main/examples/reconfigure_graph/agent.py) for an example that throttles `VisionNode` to `EveryN(5)` (1 chunk every 5) when the scene hasn't changed.

### Tools that change other nodes

A tool's function can change any node it can reach, for example the VisionNode's `system_prompt`, so the agent decides what the vision model looks for. To let tools act during the stream rather than only at the end, call `await agent.respond()` from a node of your own, e.g. on each detection. See [`examples/adaptive_vision`](examples.md#adaptive_vision).

### Alerts from tools

A tool that alerts someone, such as a `send_alert` tool, should send through one `Notifier` per video. The throttle then applies to every channel: at most N alerts, and no near-duplicates. See [Notifications](notify.md).
