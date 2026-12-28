# Supported Models & Detectors

VisionLoop separates **reasoning/vision models** (`AgentNode` and `VisionNode`) from **detectors** (`DetectionNode`). Every provider uses the same `Tool` / `@tool` definitions and `Query` interface.

## Agent & Vision Models (`visionloop.models`)

| Class | Provider / Runtime | Default Model | Environment Variables |
|---|---|---|---|
| `HostedModel` | Local Qwen3.5 (`transformers`) | `Qwen/Qwen3.5-2B` | `HF_HOME` |
| `CosmosModel` | Local NVIDIA Cosmos (`transformers`) | `nvidia/Cosmos-Reason2-2B` | `HF_HOME`, `HF_TOKEN` |
| `OpenAIModel` | OpenAI / compatible API | `gpt-4.1-mini` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` (`https://api.openai.com/v1`) |
| `OllamaModel` | Local / remote Ollama | `qwen3-vl:2b` | `OLLAMA_MODEL`, `OLLAMA_BASE_URL` / `OLLAMA_HOST` (`http://localhost:11434/v1`) |
| `GeminiModel` | Google Gemini REST API | `gemini-2.5-flash` | `GEMINI_MODEL`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `GEMINI_BASE_URL` (`https://generativelanguage.googleapis.com/v1beta`) |
| `AnthropicModel` | Anthropic Messages API | `claude-sonnet-4-20250514` | `ANTHROPIC_MODEL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` (`https://api.anthropic.com/v1`) |

All models support `VisionNode` (`describe`) and `AgentNode` (`chat` with `Tool` / `@tool` calls):

```python
from visionloop import Graph
from visionloop.agent import AgentNode, tool
from visionloop.models import AnthropicModel, CosmosModel, GeminiModel, HostedModel, OllamaModel, OpenAIModel

@tool
def send_alert(message: str) -> dict:
    """Send an alert."""
    return {"sent": message}

# Swap any model without changing tools or graph wiring:
model = GeminiModel()       # or OpenAIModel(), AnthropicModel(), OllamaModel(), HostedModel()
graph = Graph([..., AgentNode(model, "Watch the camera.", toolset=[send_alert])])
```

## Detectors (`visionloop.detection`)

| Class | Runtime | Default Model | Environment Variables |
|---|---|---|---|
| `YoloDetector` | Local CPU (OpenCV DNN) | YOLOv4-tiny (COCO) | `VISIONLOOP_CACHE` |
| `LayaDetector` | Local (`laya` + `vegaml`) | `nandakishorm/vega-U` | `HF_HOME` |
| `TevDetector` | Local (`HostedModel`) or API | `togethercomputer/Tev1-4B-experimental` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` (for remote) |
| `JevDetector` | Jev `/v1/systemone` or `laya.serve` | Server default | `JEV_API_KEY`, `JEV_BASE_URL` (`https://api.jev.ai`), `JEV_MODEL` |
| `OpenAIDetector` | OpenAI / compatible API | `gpt-4.1-mini` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` |
