# Models

A model is what the [VisionNode](vision.md) and the [AgentNode](agent.md) think with. Both take one as their first argument, `model`, and one instance can serve both:

```python
from visionloop.models import HostedModel

model = HostedModel()                                      # Qwen3.5-2B in this process
graph = Graph([..., AgentNode(model, "You watch a camera.", toolset=[alert]),
                    VisionNode(model, "You describe camera footage: what happens?")])
```

## Model

`visionloop.models.Model` is the interface. Messages and tool schemas use the OpenAI chat shape:

| method | returns | used by |
|---|---|---|
| `chat(messages, *, tools=None, max_new_tokens=512, thinking=None)` | `(content, tool_calls, stats)`; `tool_calls` is `[{id, name, arguments: dict}]` | the AgentNode's tool loop |
| `generate(messages, *, tools=None, video=None, max_new_tokens=512, thinking=None)` | `(text, stats)` | context summaries (`llm_summarizer`), your own calls |
| `describe(frames, fps, system, prompt, max_new_tokens=200)` | `(text, stats)` | the VisionNode |

- **Video** goes in a user message as `{"type": "video"}`, with the frames passed as `video=(frames, fps)`. The default `describe` does exactly that and calls `generate`, so a model only has to implement `generate` and `chat`.
- **`stats`** is `{"prompt", "new", "s"}`: prompt and new tokens, and seconds.
- **`thinking`** turns reasoning on or off for models that have the switch; `None` is the model's default.
- **`prepare()`** downloads and loads the model now; it is a no-op by default. Constructors load nothing, and a model loads on its first call if nothing prepared it. `Graph(...)` prepares the models of its nodes when it is built (see [Preparing the models](concepts.md#preparing-the-models)). Make it idempotent and thread-safe.
- **Threads:** the `VisionNode` calls `describe` on a worker thread, in the background, while the `AgentNode` calls `chat` on the graph's thread. A model shared by both must be thread-safe.

A model of your own (a rule, another API, a test double) subclasses `Model` and implements `generate` and `chat`.

## HostedModel

`HostedModel(model_id="Qwen/Qwen3.5-2B", device="", thinking=False)` runs Qwen3.5 with transformers in this process.

- **Loading:** `HostedModel()` loads nothing. `prepare()` downloads Qwen once (into the Hugging Face cache; Qwen3.5-2B is about 4 GB) and loads it onto the device; the first call does it if nothing did before, and `Graph(...)` does it for the nodes that use the model. `model.prepared` says whether it's loaded; `device`, `processor`, `model` and `gpu_name` are set from then on.
- **Device:** empty picks cuda, then mps (Apple GPU), then cpu. On CUDA it uses bf16 when the GPU has it, else fp16; fp32 on mps and cpu.
- **One instance for everything:** a lock keeps one generation at a time on the shared GPU (preprocessing included: the tokenizer isn't safe to share between threads), so the VisionNode's background descriptions, the AgentNode and the summaries can share it: they take turns.
- **Video:** it passes an even number of frames, which Qwen needs, already sampled (`do_sample_frames=False`).
- **Tool calls:** it parses Qwen's XML `<tool_call>` format (`parse_tool_calls`).
- **End of turn:** generation stops at `<|im_end|>`. The Qwen3.5 checkpoints only name `<|endoftext|>` as their end token, so without this the model ran on and wrote the next turns itself: made-up tool results and more tool calls, which were then executed. `parse_tool_calls` also keeps only the model's own turn (`own_turn`): anything after an invented `<tool_response>` or another speaker's turn is dropped.

## CosmosModel

`CosmosModel(model_id="nvidia/Cosmos-Reason2-2B", device="", thinking=False, *, trust_remote_code=True)` runs NVIDIA Cosmos-Reason2 (or Cosmos-Reason1) vision-language models in this process via Hugging Face `transformers`.

- **Variants:** `nvidia/Cosmos-Reason2-2B`, `nvidia/Cosmos-Reason2-8B`, or `nvidia/Cosmos-Reason1-7B`. These are gated on Hugging Face: accept the license on the model card and log in with `huggingface-cli login` (or set `HF_TOKEN`).
- **NIM / vLLM:** To call a remote NVIDIA NIM or vLLM server running Cosmos-Reason, use `OpenAIModel("nvidia/cosmos-reason2-8b", api_key=..., base_url="http://localhost:8000/v1")`.

## OllamaModel

`OllamaModel(model="qwen3-vl:2b", base_url=None, api_key="ollama", timeout_s=120, detail="low")` calls a local or remote Ollama server over its OpenAI-compatible API (`OLLAMA_BASE_URL` / `OLLAMA_HOST`, default `http://localhost:11434/v1`). No API key is needed.

## GeminiModel

`GeminiModel(model="gemini-2.5-flash", api_key=None, base_url=None, timeout_s=60)` calls Google Gemini's `generateContent` API (`GEMINI_API_KEY` or `GOOGLE_API_KEY`). Frames go in as inline JPEGs, tools as `functionDeclarations`.

## AnthropicModel

`AnthropicModel(model="claude-sonnet-4-20250514", api_key=None, base_url=None, timeout_s=60)` calls Anthropic's Messages API (`ANTHROPIC_API_KEY`). Frames go in as base64 JPEGs, tools as `input_schema` / `tool_use` / `tool_result`.

## OpenAIModel

`OpenAIModel(model="gpt-4.1-mini", api_key=None, base_url=None, timeout_s=60, detail="low")` calls the OpenAI chat completions API.

- **Vision:** the frames go in as JPEG images (with `detail`), after a line that says how many frames and at what rate.
- **Tools:** schemas go in `tools`; the reply's `tool_calls` come back in the library's format (`arguments` parsed from JSON). The tool loop's own messages are converted: call ids are added where they're missing and tool results answer the call they follow.
- **Any OpenAI-compatible server** works through `base_url` (vLLM, Ollama, a proxy). A server that needs no key still wants a non-empty one.
- **Errors:** an HTTP error raises a `RuntimeError` with the status and the server's message; it never contains the key.
- `thinking` is ignored: the API has no such switch.

## Credentials

One rule for every external provider: **constructor arguments win, then environment variables.** A class that has no key either way raises a `ValueError` that names the variable when it's built. Keys are only sent in the request's `Authorization` header: they aren't logged, put in errors or shown by `repr()`.

| class | arguments | environment variables | default |
|---|---|---|---|
| `models.OpenAIModel` | `api_key`, `base_url` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` | `https://api.openai.com/v1` |
| `detection.OpenAIDetector` | `api_key`, `base_url`, or an `OpenAIModel` as `model` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` | `https://api.openai.com/v1` |

```python
OpenAIModel()                                                    # OPENAI_API_KEY (and OPENAI_BASE_URL)
OpenAIModel("gpt-4.1", api_key=key)                              # the argument wins
OpenAIModel("qwen2.5-vl", api_key="none", base_url="http://localhost:8000/v1")   # a local server
```

`visionloop.models.openai_credentials(api_key, base_url)` applies the rule, for classes of your own.
