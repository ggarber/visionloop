# Getting started

## Install

```bash
pip install visionloop
```

That's everything: the detectors (Laya, YOLO, OpenAI), the models (Qwen3.5 in this process, OpenAI), memory, the transport and notifications. You also need `ffmpeg` and `ffprobe` on `PATH` (`brew install ffmpeg`, `apt install ffmpeg`). The example below needs nothing else: no GPU, no API key, no model download.

## A first agent

A video file goes through a `MediaSource` in 4 s chunks. A `DetectionNode` decodes each chunk and asks a tiny detector of its own whether the picture moves. The `AgentNode` keeps one context line per chunk and, at the end, asks its model what to do. The model is a stand-in with one rule, so it runs anywhere.

The whole file is [`examples/getting_started/agent.py`](https://github.com/ggarber/visionloop/tree/main/examples/getting_started/agent.py). Without `--source` it makes a 12 s test video first: 4 s of a still picture, then a moving test pattern.

```python
from PIL import ImageChops, ImageStat

from visionloop import ContextUpdate, DetectionResult, Graph, AgentResult, ToolResponse, VisionResult
from visionloop.agent import AgentNode, Tool
from visionloop.detection import DetectionNode, Detector, Query
from visionloop.media import MediaSource
from visionloop.models import Model


class MotionDetector(Detector):
    """P(movement) from how much consecutive frames differ."""

    def detect(self, clip, query):
        diffs = [ImageStat.Stat(ImageChops.difference(a.convert("L"), b.convert("L"))).mean[0] / 255
                 for a, b in zip(clip.frames, clip.frames[1:])]
        p = min(1.0, 10 * max(diffs, default=0.0))
        return DetectionResult(detected=p >= query.threshold, probability=round(p, 4),
                         label_probabilities={"movement": round(p, 4), "nothing": round(1 - p, 4)},
                         targets=list(query.targets), answers={}, duration_s=clip.duration_s,
                         segment=clip.segment)


class RuleModel(Model):
    """A stand-in for a model: calls send_alert once if any context line has movement."""

    def chat(self, messages, *, tools=None, **kw):
        if messages[-1]["role"] == "tool":
            return "I alerted the owner.", [], {"s": 0.0}
        moving = [l for l in messages[-1]["content"].splitlines() if "movement" in l]
        if moving:
            return "", [{"id": "1", "name": "send_alert", "arguments": {"message": "Movement: " + moving[0]}}], {"s": 0}
        return "Nothing moved.", [], {"s": 0.0}


alert = Tool("send_alert", "Notify the owner.", {"type": "object", "properties": {"message": {"type": "string"}}},
             lambda a: print("ALERT  ", a["message"]) or {"delivered": True})
camera = MediaSource(source="video.mp4", realtime=False)   # a file, read as fast as it decodes
graph = Graph([
    camera,
    DetectionNode(Query(criteria={"movement": "the picture moves", "nothing": "a still picture"},
                        targets=["movement"], threshold=0.1), MotionDetector()),
    AgentNode(RuleModel(), "You watch a camera. Call send_alert if something moved.", toolset=[alert],
              events=(VisionResult, DetectionResult)),
])
graph.subscribe(ContextUpdate, lambda u: print("context", u.line))
graph.subscribe(ToolResponse, lambda r: print("tool   ", r.name, "->", r.result))
graph.subscribe(AgentResult, lambda r: print("answer ", r.text))

camera.start()
camera.wait()      # a file ends by itself
graph.close()      # End: the AgentNode answers; then every node is closed (the camera's chunks are removed)
```

```bash
python examples/getting_started/agent.py                  # or --source video.mp4
```

```
context <detection start="00:00" end="00:04" mode="realtime">nothing detected (p=0.00)</detection>
context <detection start="00:04" end="00:08" mode="realtime">movement (p=0.23)</detection>
context <detection start="00:08" end="00:12" mode="realtime">movement (p=0.21)</detection>
ALERT   Movement: <detection start="00:04" end="00:08" mode="realtime">movement (p=0.23)</detection>
tool    send_alert -> {'delivered': True}
answer  I alerted the owner.
```

What happened:

1. The graph published `Begin`. The camera pushed each 4 s chunk as a `MediaSegment`.
2. The `DetectionNode` decoded it into frames (`await segment.decode()`) and published a `DetectionResult`. The `AgentNode` turned it into a context line (`ContextUpdate`).
3. `graph.close()` published `End`. The `AgentNode` ran its tool loop, with one prompt (its system prompt) and a user message built from the context, the `<timeline>` of those lines: the model called `send_alert`, then answered (`AgentResult`). Then the graph closed every node, which removed the camera's temporary files.

## Make it real

Swap the parts one at a time. Nothing else changes.

**A real model.** `HostedModel` runs Qwen3.5 in this process; `OpenAIModel` calls OpenAI, or any OpenAI-compatible server (see [Models](models.md) for credentials):

```python
from visionloop.models import HostedModel, OpenAIModel

model = HostedModel()                    # Qwen/Qwen3.5-2B on cuda, mps or cpu
model = OpenAIModel("gpt-4.1-mini")      # OPENAI_API_KEY from the environment, or api_key="..."
AgentNode(model, "You watch a camera. Call send_alert if a person is there.", toolset=[alert])
```

`HostedModel()` loads nothing yet: `Graph(...)` prepares the models of its nodes, so building the graph downloads Qwen the first time (about 4 GB) and loads it (seconds). `Graph([...], prepare=False)` would load it on first use instead. See [Preparing the models](concepts.md#preparing-the-models).

**A description of each chunk.** Add a `VisionNode` before the `AgentNode`, with the same model: the agent then reads what happened, not only what was detected.

```python
from visionloop.vision import VisionNode

VisionNode(model, "You describe security camera footage briefly: what do the people do?")
```

The description runs in the background, so detection keeps up with live video; a segment detected while a description is still in progress is skipped, with a warning, and `End` waits for the last description (see [VisionNode](vision.md#in-the-background)).

Each node takes **one prompt**, its system prompt, as Pipecat's LLM step does (one system instruction; the rest comes from the context). The user messages are built for you: the timeline for the `AgentNode`, the frames, time range and detection for the `VisionNode`.

**A real detector.**

```python
from visionloop.detection import LayaDetector, OpenAIDetector, YoloDetector

query = Query(criteria={"person": "a person", "nothing": "no person"}, targets=["person"], threshold=0.6)
DetectionNode(query, LayaDetector())            # Laya, in this process
DetectionNode(query, OpenAIDetector())          # an OpenAI vision model (OPENAI_API_KEY)
DetectionNode(["person"])                       # YOLO on the CPU (the default); names are COCO classes
```

**A real camera.** `MediaSource()` with no arguments records the default camera; stop it with `camera.stop()`.

## Next steps

- [Nodes](detection.md): detection, vision, the [AgentNode](agent.md) (its context and tools) and notifications.
- [Memory](memory.md): what the agent keeps across sessions, with a vector store (`ChromaMemory`) or tools of your own.
- [Models](models.md): `HostedModel`, `OpenAIModel` and credentials.
- [Input and Output](camera.md): the camera, streams and ring buffers, and the [transport](transport.md) that splits an agent between a camera and a server.
- [Examples](examples.md): client and server pairs to run. Start with `basic_agent`: input over a transport, detection, vision and the agent.
