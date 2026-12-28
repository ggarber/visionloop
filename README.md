# VisionLoop

Agents that watch video. VisionLoop detects what's in a stream, describes what happens, keeps a running context, and acts with tools, as a graph of small nodes that talk over pub/sub. Think [pipecat](https://github.com/pipecat-ai/pipecat), but for video, and a graph instead of a fixed pipeline.

- **Live or recorded.** Feed it a fragmented MP4 while it arrives (a camera stream, an upload) and segments are analysed before the stream ends. A regular mp4 is cut by time once it's complete.
- **Cheap first.** A small detector looks at every segment; the model only describes segments where something was found.
- **Local or hosted models.** [Laya](https://pypi.org/project/laya/) or YOLO for detection and Qwen3.5 (`HostedModel`) for vision and tool calling, on one GPU, Apple Silicon or the CPU. Or OpenAI for both (`OpenAIDetector`, `OpenAIModel`).
- **Camera to server in one command.** `visionloop-client ws://server:8765` records the default camera in chunks, runs YOLO, and sends the seconds before and after a person appears (see [the default client](docs/client.md)).
- **Small and hackable.** The core needs only Pillow and ffmpeg. Detectors, models and tools are small interfaces you can swap for your own.

VisionLoop only moves events between nodes. It knows nothing about HTTP, sessions or where the media comes from: your app builds a graph, feeds it media, and subscribes to the events it cares about.

## Install

```bash
pip install visionloop
```

One install for everything: the graph, media input (camera, streams, ring buffer), the transport, the detectors (Laya, YOLO, OpenAI), the models (Qwen3.5 in-process, OpenAI), memory (Chroma) and notifications. It brings PyTorch, so it's a few GB; the models are only downloaded when first used.

Python 3.10+, with `ffmpeg` and `ffprobe` on `PATH`. For development, clone it and `pip install -e .` (or `uv sync`). The latest `main`: `pip install git+https://github.com/ggarber/visionloop`.

**Start with [Getting started](docs/getting-started.md)**: a whole agent that runs without a GPU or an API key ([`examples/getting_started/agent.py`](examples/getting_started/agent.py)), and how to make it real.

## The idea

```
MediaSource / StreamSource: a camera, a file or fMP4 bytes -> MediaSegment, pushed into the graph

Graph (one dispatch thread, running an asyncio loop):
  Begin          (from the graph, first)
  MediaSegment   -> DetectionNode -> await segment.decode(), then DetectionResult (.segment set)
  DetectionResult      -> AgentNode     (with events=(VisionResult, DetectionResult): the segment's <detection> line) -> ContextUpdate
  DetectionResult      -> VisionNode    (only if detected, not while busy; model.describe in the background) -> VisionResult (queued)
  VisionResult   -> AgentNode     (adds the <perception> line) -> ContextUpdate
  End            -> AgentNode     (from graph.end() / close(), after the background work; tool loop with model.chat) -> ToolRequest, ToolResponse, AgentResult
  close()        -> every node's close(): temporary files removed, connections closed
```

- **Nodes subscribe to event types and publish events.** Every event inherits from `Event` and records its `source` (the node that published it); a node never receives its own events. A node doesn't know who consumes what it publishes, so nodes can be added, removed or swapped without touching the others.
- **One dispatch thread per graph**, running an asyncio event loop. Items pushed from outside (`graph.push`) are queued and handled one at a time, in order. Handlers are plain functions or `async def` coroutines, awaited one after the other. `await self.publish(event)` dispatches to every subscriber right away, depth first, so one segment goes through the whole graph before the next one starts. Handlers never run at the same time, and nodes need no locks. Slow work a node must not wait for (the `VisionNode`'s description) runs in the background with `node.track(coroutine)`; what it publishes is queued.
- **Building the graph prepares the models.** `Graph(nodes)` calls every node's `setup()`, then its `prepare()`: detectors, models and memories download and load then (once; constructors load nothing), so the first `Graph(...)` can take a while and logs it. `Graph(nodes, prepare=False)` leaves them to load on first use.
- **Lifecycle: `Begin` → items → `End` → `close()`.** The graph publishes `Begin` first and `End` once (`graph.end()`, or `graph.close()`), after the background work has finished (so the agent sees the last description), then `close()` releases every node, in reverse order.
- **Segments decode themselves.** `clip = await segment.decode(fps, max_count, max_px)` runs ffmpeg in a worker thread once per set of options; every node asking for the same options shares that clip.
- **Subscribers are called in the order the nodes were added.** Put nodes that must see an item first earlier in the list. For example, the `AgentNode` goes before the `VisionNode`, so it records each detection before the description starts.
- **A handler that raises doesn't stop the graph.** An `Error` (node, data, exception, segment) is published instead, and the item's other subscribers still get it.

## Packages

| package | what |
|---|---|
| `graph.py` | `Node`, `Graph` (`push`, `publish`, `track`, `prepare`, `end`, `close`, `cancel`) |
| `data.py` | `Event` and the built-in events: `Begin`, `MediaSegment`, `ReleasedSegment`, `DetectionResult`, `VisionResult`, `ContextUpdate`, `ToolRequest`, `ToolResponse`, `AgentResult`, `End`, `Error` |
| `media/` | `MediaSource`: records a camera (or a file) with ffmpeg in chunks (`chunk_s`, default `1.0` s, configurable). `RingBuffer`: helper used by sender `TransportNode`s to keep the last seconds and release them, then live media, around detections. `StreamSource`: cuts a fragmented MP4 into segments while it arrives, or a regular mp4 by time once it's complete. Frame helpers (`extract`, `pick`, `contact_sheet`) |
| `detection/` | `Detector` interface and `Query` (labels, targets, threshold). `LayaDetector` (local), `TevDetector` (local Tev1 or API), `YoloDetector` (local, OpenCV, COCO classes), `JevDetector` (Jev `/v1/systemone` API), `OpenAIDetector` (OpenAI API, JSON probabilities per label). `DetectionNode(query, detector=YoloDetector())`: decodes each segment, publishes the clip and the detection; `query` is a `Query` or object names (`["person", "dog"]`) |
| `models/` | `Model` interface (`chat`, `generate`, `describe`), shared by the VisionNode and the AgentNode. `HostedModel`: Qwen3.5 with transformers in this process, with its `<tool_call>` parser. `OpenAIModel`, `OllamaModel`, `GeminiModel`, `AnthropicModel` |
| `vision/` | `VisionNode(model, system_prompt)`: describes the segments where something was detected, in the background; a segment detected while a description is in progress is skipped, with a warning (`skip_if_busy=False` describes them all). One prompt, the system prompt (what to describe); the user message is built from the clip |
| `agent/` | `AgentNode(model, system_prompt)`: keeps the context and, at the end, runs the tool loop. One prompt, the system prompt; the user message is the context's timeline. `Context`: tagged lines per window, compacted into a running summary (`llm_summarizer`). `Tool`, `@tool`, `Toolset`, `graph_tools` |
| `memory/` | `Memory` interface (`add`, `search`, `clear`) and `ChromaMemory` (Chroma in-process, persistent in a folder): what an `AgentNode` keeps across sessions |
| `transport/` | `TransportNode`: one graph in two processes, over a WebSocket |
| `client.py` | `Client` and the `visionloop-client` command: MediaSource ► DetectionNode ► TransportNode (with internal RingBuffer) |
| `notify.py` | `Notifier`: throttles what an agent sends (at most N per video, no near-duplicates) and fans it out to channels (`WebhookChannel`, `CallbackChannel`) |
| `utils/` | helpers for any node: throttles (`SkipIfBusy`, `MinInterval`, `EveryN`, `Throttle`) that decide whether work may start now or is skipped |
| `device.py` | picks cuda, mps or cpu |

## Models and credentials

The `VisionNode` and the `AgentNode` both take a `model`, and one instance can serve both: `HostedModel()` (Qwen3.5 in this process) or `OpenAIModel("gpt-4.1-mini")`. External providers follow one rule: **constructor arguments win, then environment variables** (`OPENAI_API_KEY`, `OPENAI_BASE_URL`). Keys are never logged. See [docs/models.md](docs/models.md).

## Memory

`AgentNode(model, ..., memory=ChromaMemory("memory/"))` keeps what it learns across sessions in [Chroma](https://www.trychroma.com), an open-source vector database running in-process (no server or API key). Before it answers, the best matches for the session's timeline go into its prompt as `<memories>`; the model gets `remember` and `recall` tools; `remember_session=True` stores each session. Any store can implement `Memory`, or you can build memory from plain tools. See [docs/memory.md](docs/memory.md) and `examples/memory/`.

## One process

```python
from visionloop import Graph, AgentResult
from visionloop.agent import AgentNode, Tool
from visionloop.detection import DetectionNode, LayaDetector, Query
from visionloop.media import StreamSource
from visionloop.models import HostedModel
from visionloop.vision import VisionNode

model = HostedModel("Qwen/Qwen3.5-2B")      # or OpenAIModel("gpt-4.1-mini")
alert = Tool("send_alert", "Notify the owner.", {"type": "object", "properties": {"message": {"type": "string"}}},
             lambda args: print("ALERT", args["message"]) or {"ok": True})
graph = Graph([
    DetectionNode(Query(criteria={"person": "a human being", "nothing": "an empty scene"},
                        targets=["person"], threshold=0.8), LayaDetector()),
    VisionNode(model, "Describe what people do, in 2 sentences."),
    AgentNode(model, "You watch a camera. Call send_alert if someone is there.", toolset=[alert]),
])
graph.subscribe(AgentResult, lambda r: print(r.text, r.tool_calls))

source = StreamSource(graph)
with open("clip.mp4", "rb") as f:
    while chunk := f.read(64 * 1024):   # e.g. as a request body arrives
        source.feed(chunk)
source.end("clip.mp4")      # cuts it by time if it isn't a fragmented MP4
graph.close()               # End: the agent answers; then the nodes and the source's files are released
```

Each node takes one prompt, its system prompt, as in Pipecat's LLM step (one system instruction; the rest comes from the context). The user messages are built for you: the `AgentNode` sends the timeline of the context, the `VisionNode` the frames with the clip's time range and detection.

## Two machines, the default client, and tracing

- A **`TransportNode`** (`visionloop.transport`) connects a graph to a graph in another process over a WebSocket, forwarding events and media both ways. One agent can then run part on a camera (decode, detect) and part on a server (describe, plan). See [docs/transport.md](docs/transport.md) and `examples/distributed/`.
- **The default client** (`visionloop-client ws://server:8765 --objects person,dog`, or `Client("ws://server:8765", objects=["person"]).run()`): MediaSource ► DetectionNode ► TransportNode. While nothing is detected the `TransportNode`'s internal `RingBuffer` keeps the last 8 s and sends nothing; then it sends those 8 s and the live chunks until nothing has been seen for 15 s. See [docs/client.md](docs/client.md).
- **`TRACE=1`** logs every event published in a graph, with its source, and every node that handles it. See [docs/tracing.md](docs/tracing.md).

## Examples

[`examples/getting_started/`](examples/getting_started/) runs in one process, as do [`examples/memory/`](examples/memory/) and [`examples/reconfigure_graph/`](examples/reconfigure_graph/). The others are a `server.py` (the analysis) and a `client.py` (the camera, or `--source video.mp4`):

- [`basic_agent/`](examples/basic_agent/): the four parts of an agent in their simplest form: a `TransportNode` as input, a `DetectionNode` (YOLO), a `VisionNode` and an `AgentNode` sharing one model (Qwen in-process, or `--model openai`) that summarizes what happened.
- [`adaptive_vision/`](examples/adaptive_vision/): the agent has a tool that changes the VisionNode's system prompt during the stream, so it decides what the vision model looks for (it plans on each detection, not only at the end).
- [`print_detections/`](examples/print_detections/): a detector and a node of your own on the server, no model or GPU needed; the client sends every chunk.
- [`alert_on_person/`](examples/alert_on_person/): the default client (YOLO) sends the video around each person; the server detects (Laya, or `--detector openai`), describes and decides whether to call a `send_alert` tool with one model (`HostedModel`, or `--model openai`).
- [`distributed/`](examples/distributed/): the client detects objects and sends only the detections; the server plans with them (a rule, `--llm hosted` or `--llm openai`).
- [`occupancy/`](examples/occupancy/): the client sends its YOLO detections with their boxes; the server counts people per chunk, alerts over a limit and answers with the totals.
- [`dynamic_tools/`](examples/dynamic_tools/): a planner whose tools change while it runs.
- [`memory/`](examples/memory/): two sessions in one process, the second recalls the first: with `ChromaMemory` (`vector.py`) or with tools over a JSON file (`facts.py`).
- [`reconfigure_graph/`](examples/reconfigure_graph/): an `AgentNode` with `graph_tools=True` that throttles `VisionNode` to `EveryN(5)` at runtime using `configure_node`.

## Documentation

The full docs are Markdown in [`docs/`](docs/index.md): getting started, concepts, data, Input and Output (camera, stream, transport, the default client), the nodes (detection, VisionNode, AgentNode with its context, tools and memory, notifications), models, examples and an API reference generated from the docstrings. They build into an HTML site with [MkDocs](https://www.mkdocs.org/):

```bash
make docs          # HTML into site/   (uv run --only-group docs mkdocs build --strict)
make docs-serve    # live preview at http://127.0.0.1:8000
```

## Development

```bash
make check     # lint (ruff, black), unit tests, the examples end to end, docs, package: what CI runs
make test      # only the unit tests: no models, GPU or API keys (the media tests need ffmpeg)
make test-models  # unit tests + local model tests (Qwen, YOLO); VISIONLOOP_TEST_MODEL overrides the checkpoint
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow, and how docs and releases are published. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENSE](LICENSE).
