---
hide:
  - navigation
  - toc
---

<div class="vg-hero" markdown>

<span class="vg-eyebrow">Vision Agents · Pub/Sub Graph</span>

# Vision<span class="vg-accent">Loop</span>

<p class="vg-tagline">Agents that watch video: detect, describe, keep context and act with tools, as a graph of nodes.</p>

[Get started](getting-started.md){ .md-button .md-button--primary }
[Examples](examples.md){ .md-button }
[GitHub](https://github.com/ggarber/visionloop/tree/main){ .md-button }

</div>

```python
graph = Graph([
    MediaSource(),                                      # the camera, in chunks
    DetectionNode(["person"]),                          # cheap check on every segment
    VisionNode(vision_model, "Describe what happens."), # only where something was found
    AgentNode(llm, "You watch a camera. ..."),          # timeline, tools, the answer
])
```

<div class="grid cards" markdown>

-   :material-video-outline:{ .lg } **Live or recorded**

    ---

    Feed it a camera or a fragmented MP4 while it arrives: segments are analysed before the stream ends.

-   :material-filter-variant:{ .lg } **Cheap first**

    ---

    A small detector looks at every segment; the model only describes the ones where something was found.

-   :material-chip:{ .lg } **Local or hosted models**

    ---

    Laya or YOLO and Qwen3.5 (`HostedModel`) on a GPU, Apple Silicon or the CPU, or OpenAI for detection and the model.

-   :material-robot-outline:{ .lg } **Agents with tools and memory**

    ---

    The `AgentNode` keeps a tagged timeline, calls tools, sends throttled alerts and remembers across sessions.

-   :material-lan-connect:{ .lg } **Camera to server**

    ---

    `visionloop-client ws://server:8765` records the camera and sends the seconds around each detection.

-   :material-puzzle-outline:{ .lg } **Small and hackable**

    ---

    About 4,300 lines. Detectors, models, memory and tools are small interfaces you can swap.

</div>

## How it fits together

<figure class="vg-flow" markdown="0">
<svg viewBox="0 0 1000 390" role="img" aria-labelledby="vg-flow-title vg-flow-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="vg-flow-title">How a VisionLoop agent fits together</title>
  <desc id="vg-flow-desc">A MediaSource cuts a camera or a file into segments, a DetectionNode checks every segment with a detector, a VisionNode describes only the segments where something was found with a vision model, and an AgentNode puts the observations on its timeline and acts with tools, memory, and an LLM, with dynamic setup back to VisionNode.</desc>
  <defs>
    <marker id="vg-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path class="vg-arrowhead" d="M0,0 L10,5 L0,10 z"/>
    </marker>
  </defs>
  <path class="vg-link vg-link--bypass" d="M386,110 V62 Q386,44 404,44 H870 Q888,44 888,62 V106" marker-end="url(#vg-arrow)"/>
  <text class="vg-label" x="637" y="36">descriptions (and optionally detections) go on the timeline</text>
  <path class="vg-link vg-link--bypass" d="M835,110 V88 Q835,76 823,76 H664 Q652,76 652,88 V106" marker-end="url(#vg-arrow)"/>
  <text class="vg-label" x="744" y="94">dynamic setup</text>
  <path class="vg-link" d="M230,158 H282" marker-end="url(#vg-arrow)"/>
  <path class="vg-link" d="M486,158 H538" marker-end="url(#vg-arrow)"/>
  <path class="vg-link vg-link--bypass" d="M742,158 H794" marker-end="url(#vg-arrow)"/>
  <text class="vg-label" x="512" y="146">found</text>
  <g class="vg-node">
    <rect x="30" y="110" width="200" height="96" rx="14"/>
    <text class="vg-kicker" x="130.0" y="136">INPUT</text>
    <text class="vg-title" x="130.0" y="162">MediaSource</text>
    <text class="vg-sub" x="130.0" y="182">a camera or a file,</text>
    <text class="vg-sub" x="130.0" y="197">in chunks</text>
  </g>
  <g class="vg-node">
    <rect x="286" y="110" width="200" height="96" rx="14"/>
    <text class="vg-kicker" x="386.0" y="136">DETECT</text>
    <text class="vg-title" x="386.0" y="162">DetectionNode</text>
    <text class="vg-sub" x="386.0" y="182">a cheap check</text>
    <text class="vg-sub" x="386.0" y="197">on every segment</text>
  </g>
  <g class="vg-node">
    <rect x="542" y="110" width="200" height="96" rx="14"/>
    <text class="vg-kicker" x="642.0" y="136">DESCRIBE</text>
    <text class="vg-title" x="642.0" y="162">VisionNode</text>
    <text class="vg-sub" x="642.0" y="182">only where something</text>
    <text class="vg-sub" x="642.0" y="197">was found</text>
  </g>
  <g class="vg-node vg-node--accent">
    <rect x="798" y="110" width="180" height="96" rx="14"/>
    <text class="vg-kicker" x="888.0" y="136">DECIDE</text>
    <text class="vg-title" x="888.0" y="162">AgentNode</text>
    <text class="vg-sub" x="888.0" y="182">timeline, tool loop,</text>
    <text class="vg-sub" x="888.0" y="197">alerts and the answer</text>
  </g>
  <path class="vg-link vg-link--model" d="M386,252 V210" marker-end="url(#vg-arrow)"/>
  <g class="vg-model">
    <rect x="301.0" y="252" width="170" height="56" rx="28"/>
    <text class="vg-title vg-title--sm" x="386" y="276">Detector</text>
    <text class="vg-sub" x="386" y="295">YOLO · Laya · OpenAI</text>
  </g>
  <path class="vg-link vg-link--model" d="M642,252 V210" marker-end="url(#vg-arrow)"/>
  <g class="vg-model">
    <rect x="557.0" y="252" width="170" height="56" rx="28"/>
    <text class="vg-title vg-title--sm" x="642" y="276">Vision model</text>
    <text class="vg-sub" x="642" y="295">Qwen3.5 · Cosmos · OpenAI</text>
  </g>
  <path class="vg-link vg-link--model" d="M888,248 V210" marker-end="url(#vg-arrow)"/>
  <g class="vg-model">
    <rect x="824" y="248" width="128" height="52" rx="26"/>
    <text class="vg-title vg-title--sm" x="888" y="271">LLM</text>
    <text class="vg-sub" x="888" y="289">Qwen3.5 · OpenAI</text>
  </g>
  <path class="vg-link vg-link--model" d="M773,320 V232 Q773,222 785,222 H812 V210" marker-end="url(#vg-arrow)"/>
  <g class="vg-model">
    <rect x="710" y="320" width="126" height="52" rx="26"/>
    <text class="vg-title vg-title--sm" x="773" y="343">Tools</text>
    <text class="vg-sub" x="773" y="361">@tool · Toolset</text>
  </g>
  <path class="vg-link vg-link--model" d="M964,320 V210" marker-end="url(#vg-arrow)"/>
  <g class="vg-model">
    <rect x="864" y="320" width="126" height="52" rx="26"/>
    <text class="vg-title vg-title--sm" x="927" y="343">Memory</text>
    <text class="vg-sub" x="927" y="361">Chroma · KVStore</text>
  </g>
</svg>
</figure>

VisionLoop only moves events between nodes. It knows nothing about HTTP, sessions or where the media comes from: your app builds a graph, feeds it media, and subscribes to the data it cares about.

## Why a loop instead of one VLM?

Asking a single vision-language model to watch every frame, remember what happened earlier, and call tools doesn't hold up on live or long-running video. Splitting the work into a loop of small nodes solves four practical problems:

<div class="grid cards" markdown>

-   :material-cash-fast:{ .lg } **Cheap first**

    ---

    Running a VLM on every chunk of an empty room wastes GPU and API budget. A `DetectionNode` (e.g. YOLO on CPU or a Raspberry Pi) checks every segment cheaply, and a sender `TransportNode` uses an internal `RingBuffer` to hold media locally until something is detected. `VisionNode` only runs when something was found (`only_detected=True`).

-   :material-speedometer:{ .lg } **Keep up with live video**

    ---

    Describing a clip takes seconds of model time—often longer than a live segment lasts. `VisionNode` runs `model.describe` in the background (`node.track`) and skips new detections while busy (`skip_if_busy=True`), so detection and the timeline never stall.

-   :material-timeline-clock-outline:{ .lg } **Context across time**

    ---

    A single VLM call only sees one short clip. `AgentNode` accumulates an ordered `<timeline>` across the whole stream, compacts older windows (`Context`), and recalls cross-session `Memory` before deciding what to do.

-   :material-source-branch:{ .lg } **Tool loops & edge-to-cloud split**

    ---

    Separating detection, description, and planning lets `AgentNode` run multi-turn tool loops (`Notifier` alerts, dynamic tools, or updating `VisionNode.system_prompt` mid-stream) and split across machines via `TransportNode`—while still sharing one model (`HostedModel` or `OpenAIModel`) in one process.

</div>

## Install

```bash
pip install visionloop
```

One install for everything: the graph, media input (camera, streams, ring buffer), the transport, the detectors (Laya, YOLO, OpenAI), the models (Qwen3.5 in-process, OpenAI), memory (Chroma) and notifications. It brings PyTorch, so it's a few GB; the models are only downloaded when first used.

Python 3.10+, with `ffmpeg` and `ffprobe` on `PATH`. Start with [Getting started](getting-started.md): a whole agent that runs without a GPU or an API key.

## Where to go next

| page | what |
|---|---|
| [Getting started](getting-started.md) | install, a first agent that runs anywhere, and how to make it real |
| [Concepts](concepts.md) | the graph, nodes, pub/sub, ordering, the lifecycle (`Begin`, `End`, `close()`), errors and threading |
| [Data](data.md) | the data types nodes pass around |
| **Input and Output** | |
| [Camera](camera.md) | `MediaSource`: a camera or a file, in chunks |
| [MediaSegment & RingBuffer](stream.md) | `MediaSegment.decode()`, `RingBuffer` |
| [Transport](transport.md) | `TransportNode`: one agent split across two machines (e.g. camera and server) over WebSocket |
| [Default client](client.md) | `visionloop-client`: camera ► ring buffer ► YOLO ► server, as a class or from the command line |
| **Nodes** | |
| [DetectionNode](detection.md) | `DetectionNode`; `YoloDetector`, `LayaDetector`, `TevDetector`, `JevDetector`, `OpenAIDetector`, writing your own |
| [VisionNode](vision.md) | `VisionNode(model, ...)` and its prompts |
| [AgentNode](agent.md) | `AgentNode(model, ...)`: its [context](agent.md#context) (compaction, transcript) and [tools](agent.md#tools) |
| [Memory](memory.md) | what the AgentNode keeps across sessions: `ChromaMemory`, recall into the prompt, `remember` / `recall` tools, memory with your own tools |
| [Notifications](notify.md) | part of AgentNode: `Notifier`, throttling, channels, for the alerts its tools send |
| [Models](models.md) | `Model`, `HostedModel`, `CosmosModel`, `OpenAIModel`, `OllamaModel`, `GeminiModel`, `AnthropicModel`, credentials |
| [Tracing](tracing.md) | `TRACE=1`: log every item and every node that handles it |
| [Examples](examples.md) | runnable examples |
| [API reference](api.md) | generated from the docstrings |
| [Development](development.md) | tests, and building these docs |
