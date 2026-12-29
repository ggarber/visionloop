# Examples

The examples are in [`examples/`](https://github.com/ggarber/visionloop/tree/main/examples), one folder each. [`getting_started/agent.py`](getting-started.md), [`memory/`](#memory) and [`reconfigure_graph/agent.py`](#reconfigure_graph) run in one process, without a GPU or an API key. Every other folder has a **`server.py`** that runs the agent's analysis and a **`client.py`** that records the camera, or a file with `--source video.mp4`, and sends it over a WebSocket. Start the server first:

```bash
pip install visionloop
python examples/<name>/server.py                    # listens on ws://0.0.0.0:8765 (--port to change)
python examples/<name>/client.py                    # the default camera; --url ws://SERVER:8765, --source video.mp4
```

The client runs until Ctrl-C, `--duration S`, or the end of its `--source` file. It then ends its graph (`End` goes to the server), prints what the server sent back, and closes it. Add `TRACE=1` to either side to [trace](tracing.md) what flows through it.

| example | client | server |
|---|---|---|
| `basic_agent` | sends every chunk | the four parts of an agent: transport in, detection (YOLO), vision and the agent (Qwen or OpenAI) |
| `adaptive_vision` | sends every chunk | the agent has a tool that changes the VisionNode's system prompt during the stream |
| `print_detections` | sends every chunk | its own detector and node, no model |
| `alert_on_person` | the [default client](client.md): YOLO, then the video around each person | Laya + Qwen (or OpenAI): detect, describe, alert |
| `distributed` | detects, and sends only the detections | plans with the detections in its context |
| `occupancy` | the default client, also sending its YOLO detections (with boxes) | counts people per chunk, alerts over a limit, totals at the end; no model |
| `dynamic_tools` | sends every chunk | a planner whose tools change while it runs (`arm` adds `sound_alarm`) |

## basic_agent

The four parts of a VisionLoop agent, in their simplest form:

```
TransportNode (input) ─► DetectionNode ─► AgentNode ◄─ VisionNode
 the client's segments    YOLO: --objects    timeline,     describes the windows
                                             answers at End where something was found
```

- **Input:** the client sends every chunk over a WebSocket, and the server's `TransportNode` pushes each one into the graph as a `MediaSegment`.
- **Detection:** `DetectionNode` decodes each segment once and asks the detector about `--objects` (default `person`). The detector is `YoloDetector` by default: OpenCV, no GPU. `--detector laya` and `--detector openai` swap in the others.
- **Vision:** `VisionNode` describes the windows where something was found, in the background: detection keeps going meanwhile, a window detected while a description is in progress is skipped (the server logs a warning), and `End` waits for the last description.
- **Agent:** `AgentNode` keeps one line per window in its timeline, and when the client stops it answers with a summary. It has no tools.
- **Model:** one model serves vision and the agent: `HostedModel` (Qwen3.5-2B in this process) or `--model openai` (`OPENAI_API_KEY`). Building the graph loads it (and YOLO), before the server starts listening; the first run downloads them.

```bash
pip install visionloop
python examples/basic_agent/server.py                       # listens on ws://0.0.0.0:8765
python examples/basic_agent/client.py --source video.mp4    # or the default camera
```

On a hallway clip sent with `--fast`, with Qwen3.5-2B on a Mac (the perception lines are cut short here). The first description took longer than the next two windows, so they were skipped; it arrived after the last detection, and the answer still has it:

```
server   context  <detection start="00:04" end="00:08" mode="realtime">person (p=0.67)</detection>
server   context  <detection start="00:08" end="00:12" mode="realtime">person (p=0.59)</detection>
server   context  <detection start="00:12" end="00:16" mode="realtime">person (p=0.67)</detection>
...
server   context  <detection start="00:56" end="00:58" mode="realtime">nothing detected (p=0.00)</detection>
server   context  <detection start="00:04" end="00:08" mode="realtime">person (p=0.67)</detection>
                  <perception start="00:04" end="00:08" mode="realtime">A person in a light blue shirt…</perception>
server   answer   A person in a light blue shirt and black pants was detected dancing … between 00:04 and 00:08. …
```

and on the server:

```
WARNING:visionloop.vision.node:VisionNode skipped segment #2 (00:08-00:12): still describing segment #1 (00:04-00:08)
WARNING:visionloop.vision.node:VisionNode skipped segment #3 (00:12-00:16): still describing segment #1 (00:04-00:08)
```

## adaptive_vision

The agent decides what the vision model looks for. The AgentNode has a `set_vision_focus(instructions)` tool that replaces the VisionNode's system prompt while the stream runs:

```
TransportNode ─► DetectionNode ─► AgentNode ─► PlanOnDetection ─► VisionNode
                  YOLO: person, car     │  set_vision_focus(...)      ▲  reads its prompt
                                        └─────────────────────────────┘  on every window
```

- **Starting point:** the VisionNode starts with a generic prompt ("describe what happens").
- **Planning during the stream:** `PlanOnDetection`, a small node of the example, calls `await agent.respond()` as soon as something is detected (at most every 10 s), instead of waiting for the end of the stream.
- **Changing the focus:** the agent can then call `set_vision_focus`, whose function sets `vision.system_prompt`. The node sits before the VisionNode, so the new focus already applies to the window that triggered it.
- **At the end:** the agent summarizes, as usual.

```bash
pip install visionloop
python examples/adaptive_vision/server.py                   # Qwen3.5-2B; --model rules needs no GPU, --model openai
python examples/adaptive_vision/client.py --source video.mp4
```

With Qwen3.5-2B on a hallway clip, the agent chose its own focus at the first person, and the descriptions followed it:

```
vision focus  -> Describe the person: what they are wearing, what they are carrying, and what they are doing.
<perception start="00:04" end="00:08" mode="realtime">A person wearing a light blue t-shirt and black pants … carrying a white rectangular object…</perception>
<perception start="00:12" end="00:16" mode="realtime">A person wearing a white t-shirt and black leggings is seen carrying a blue pillow…</perception>
agent         -> The video begins with no activity, but a person wearing a light blue t-shirt … appears around the 4-second mark…
```

The same pattern works for any setting a tool can change on another node, such as the detector's labels or the vision model's frame count.

## print_detections

A detector and a node of your own, with no model or GPU needed. The **client** is the [default client](client.md) without detection, so it sends every chunk. The **server** decodes each chunk, checks whether the picture is mostly bright, and sends back one context line per chunk:

```bash
python examples/print_detections/server.py
python examples/print_detections/client.py --source video.mp4
```

```
server   context  <detection start="00:00" end="00:04" mode="realtime">bright (p=0.56)</detection>
server   context  <detection start="00:04" end="00:08" mode="realtime">nothing detected (p=0.42)</detection>
```

## alert_on_person

The full loop, split between a camera and a GPU server:

1. The **client** is the [default client](client.md). It runs YOLO on each chunk. When a person appears, it sends the 8 s before the person appeared, then the live video until no one has been seen for 15 s.
2. The **server** checks each chunk for a person with Laya, and describes what they do with Qwen (`HostedModel`).
3. When the client stops, the same model decides whether to call a `send_alert` tool, which a `Notifier` throttles. The context lines, tool calls and answer go back to the client.

```bash
pip install visionloop                     # on both machines; the server downloads the models once
python examples/alert_on_person/server.py
python examples/alert_on_person/client.py   # same as: visionloop-client ws://127.0.0.1:8765 --objects person
```

Use `QWEN_MODEL_ID=Qwen/Qwen3.5-0.8B` on a small server. Without a GPU, use OpenAI for both: `--detector openai` (`OpenAIDetector`) and `--model openai` (`OpenAIModel`, for the VisionNode and the AgentNode), with the key in the environment ([credentials](models.md#credentials)):

```bash
pip install visionloop
OPENAI_API_KEY=... python examples/alert_on_person/server.py --detector openai --model openai
```

## distributed

One agent on two machines, connected by a [TransportNode](transport.md). This time the video stays on the camera:

- **Client** (e.g. a camera): a `MediaSource` followed by a `DetectionNode`. It sends only `DetectionResult` events.
- **Server:** an `AgentNode` that plans with the client's detections in its context. Its tool results and answer come back to the client.

```bash
python examples/distributed/server.py
python examples/distributed/client.py --source video.mp4
```

```
client  detected   2 movement (p=1.00)
server  context    <detection start="00:08" end="00:12" mode="realtime">movement (p=1.00)</detection>
server  tool       send_alert {'message': 'Seen: <detection start="00:08" end="00:12" mode="realtime">movement (p=1.00)</detection>'}
server  response   Alerted the owner.
```

No model is needed by default:
- **DetectionResult:** a motion detector. `--detector yolo --objects person` uses YOLO on the client instead.
- **Planning:** a rule-based stand-in for a model. `--llm hosted` uses Qwen3.5 on the server instead (`HostedModel`), and `--llm openai` uses `OpenAIModel` (`OPENAI_API_KEY`; `OPENAI_MODEL` picks the model).

## occupancy

Counting people, with no model on the server:

- The **client** is the [default client](client.md) with `send=[DetectionResult]`. Every chunk's YOLO detection goes to the server, boxes included, even while the ring buffer holds the video back. With `idle_s=None`, once someone appears it keeps sending.
- The **server** is a node of its own, `Occupancy`. It counts the people in each chunk: the most "person" boxes in any one frame. It sends a context line per chunk ("nobody", "1 person", "2 people") and alerts through a `Notifier` when more than `--max-people` are in view. The Notifier drops near-duplicate alerts and stops after 3. At the end of the stream it answers with the totals.

```bash
pip install visionloop
python examples/occupancy/server.py --max-people 1      # alert when more than 1 person is in view
python examples/occupancy/client.py --source video.mp4
```

With `--max-people 0`, on a hallway clip with one person passing three times:

```
<observation start="00:04" end="00:08" mode="realtime">nobody</observation>
<observation start="00:08" end="00:12" mode="realtime">1 person</observation>
*** ALERT [warning] 1 person at 00:08 (more than 0)
...
<observation start="00:48" end="00:52" mode="realtime">1 person</observation>   (the same alert again: dropped as a near-duplicate)
Answer: Occupied 00:12 of 01:11; at most 1 person at once.
```

## dynamic_tools

[Tools](agent.md#tools) that change while the agent runs. The planner always has `arm` and `disarm`; `sound_alarm` only exists while the system is armed. Two things change the tools:

- **The model itself:** calling `arm` adds `sound_alarm` to the `Toolset` in the middle of the tool loop. The loop re-reads the tools every turn, so the model gets it on its next turn.
- **Another thread:** `--armed-after S` arms the system from a timer, as a schedule or a phone app would. A `Toolset` is thread-safe.

The server detects motion itself with a `DetectionNode` and a small detector of its own, so the client sends every chunk.

```bash
python examples/dynamic_tools/server.py                    # or --armed-after 10, or --llm hosted / openai
python examples/dynamic_tools/client.py --source video.mp4
```

```
server  ARMED      tools now: ['arm', 'disarm', 'sound_alarm']
server  tool       arm {'armed': True}
server  *** SIREN *** movement while armed
server  tool       sound_alarm {'sounded': True}
server  answer     Done: arm, sound_alarm.
```

No model is needed by default: a rule-based stand-in for a model uses only the tools it's offered on each turn. `--llm hosted` plans with Qwen3.5 instead, `--llm openai` with OpenAI.

## memory

Two sessions in one process, without a GPU or an API key: the second remembers the first. See [Memory](memory.md).

```bash
pip install visionloop
python examples/memory/vector.py      # ChromaMemory: recall into <memories>, the remember tool, remember_session
python examples/memory/facts.py       # memory with tools only: a JSON file of facts
```

```
session tuesday | memories stored: 2
  answer  Movement again; 2 memories recalled.
  recalled (score 0.83): Session answer: Noted for next time. What happened: <detection start="00:00" ...
  recalled (score 0.29): Movement in the second half of the video means the test pattern.
```

## reconfigure_graph

An `AgentNode` with `graph_tools=True` can inspect the graph (`list_nodes`) and adjust other nodes at runtime (`configure_node`). In this single-process example, when the scene hasn't changed, the agent throttles `VisionNode` to `EveryN(5)` (describing 1 chunk every 5). See [Graph reconfiguration tools](agent.md#graph-reconfiguration-tools-graph_toolstrue).

```bash
pip install visionloop
python examples/reconfigure_graph/agent.py
```

```
tool   configure_node -> {'node': 'VisionNode', 'enabled': True, 'updated': {'throttle': 'EveryN(5)'}, 'throttle': 'EveryN(5)'}
answer Throttled VisionNode to 1 chunk every 5.
```
