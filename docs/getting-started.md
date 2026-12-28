# Getting started

## Install

```bash
pip install visionloop
```

That's everything: the detectors (YOLO, Laya, Tev, Jev, OpenAI), the models (Qwen3.5, NVIDIA Cosmos, OpenAI, Ollama, Gemini, Anthropic), memory, the transport and notifications. You also need `ffmpeg` and `ffprobe` on `PATH` (`brew install ffmpeg`, `apt install ffmpeg`).

## A first agent

A video file goes through a `MediaSource` in 1 s chunks. A `DetectionNode` checks each chunk with `YoloDetector` (on the CPU), a `VisionNode` describes chunks where a person is found with Qwen3.5 (`HostedModel`), and an `AgentNode` calls `send_alert` if needed. Using `with Graph(...)` ends the stream and cleans up temporary files automatically.

The whole file is [`examples/getting_started/agent.py`](https://github.com/ggarber/visionloop/tree/main/examples/getting_started/agent.py).

```python
from visionloop import Graph
from visionloop.agent import AgentNode, tool
from visionloop.detection import DetectionNode, YoloDetector
from visionloop.media import MediaSource
from visionloop.models import HostedModel
from visionloop.vision import VisionNode


@tool
def send_alert(message: str) -> dict:
    """Notify the owner."""
    print("ALERT  ", message, flush=True)
    return {"delivered": True}


model = HostedModel()  # Qwen/Qwen3.5-2B in this process (or OpenAIModel("gpt-4.1-mini"))
camera = MediaSource(source="video.mp4", realtime=False)

with Graph(
    [
        camera,
        DetectionNode(YoloDetector(), ["person"]),
        VisionNode(model, "Describe what people do in one or two sentences."),
        AgentNode(model, "You watch a camera. Call send_alert if a person is there.", toolset=[send_alert]),
    ]
):
    camera.start()
    camera.wait()
```

```bash
python examples/getting_started/agent.py --source video.mp4
```

What happened:

1. `Graph(...)` prepared `YoloDetector` and `HostedModel` (downloading Qwen3.5-2B on first use, ~4 GB) and published `Begin`.
2. `MediaSource` pushed each chunk as a `MediaSegment`.
3. `DetectionNode` decoded each chunk once and ran `YoloDetector` (`["person"]`).
4. `VisionNode` described segments where a person was found in the background using Qwen3.5, adding `<perception>` lines to `AgentNode`'s timeline.
5. Exiting the `with Graph(...)` block published `End` (waiting for any in-flight description), ran `AgentNode`'s tool loop (`send_alert`), and closed every node, removing the temporary chunk files.

## Swapping parts

Swap the detector, model, or input one at a time. Nothing else changes.

**Another model.** All models share the same interface:

```python
from visionloop.models import CosmosModel, GeminiModel, HostedModel, OpenAIModel

model = HostedModel()                    # Qwen/Qwen3.5-2B on cuda, mps or cpu
model = CosmosModel()                    # nvidia/Cosmos-Reason2-2B (NVIDIA Cosmos)
model = OpenAIModel("gpt-4.1-mini")      # OPENAI_API_KEY from the environment
model = GeminiModel()                    # GEMINI_API_KEY from the environment
```

**Another detector.**

```python
from visionloop.detection import DetectionNode, LayaDetector, OpenAIDetector, Query, YoloDetector

query = Query(criteria={"person": "a person", "nothing": "no person"}, targets=["person"], threshold=0.6)
DetectionNode(YoloDetector(), ["person"])   # YOLO on the CPU (COCO classes)
DetectionNode(LayaDetector(), query)        # Laya, in this process
DetectionNode(OpenAIDetector(), query)      # an OpenAI vision model (OPENAI_API_KEY)
```

**A live camera.** `MediaSource()` with no arguments records the default camera; stop it with `camera.stop()`.

## Next steps

- [Nodes](detection.md): detection, vision, the [AgentNode](agent.md) (its context and tools) and notifications.
- [Memory](memory.md): what the agent keeps across sessions, with a vector store (`ChromaMemory`) or tools of your own.
- [Models](models.md): `HostedModel`, `CosmosModel`, `OpenAIModel`, `GeminiModel`, `AnthropicModel`, `OllamaModel` and credentials.
- [Input and Output](camera.md): the camera, streams and ring buffers, and the [transport](transport.md) that splits an agent between a camera and a server.
- [Examples](examples.md): client and server pairs to run. Start with `basic_agent`: input over a transport, detection, vision and the agent.
