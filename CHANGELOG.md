# Changelog

All notable changes to visionloop (`pip install visionloop`). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor version may break the API).

## 0.5.0 - 2026-12-28

### Added
- `Graph` context manager (`with Graph(...) as graph:` calls `close()` on normal exit and `cancel(wait=True)` on exception).
- `CosmosModel` in `visionloop.models` for NVIDIA Cosmos-Reason2 (`nvidia/Cosmos-Reason2-2B` / `8B`) via Hugging Face `transformers`, with JSON `<tool_call>` parsing and `trust_remote_code` support in `HostedModel`.
- `VisionNode(..., window_s=0.0)` to group consecutive short `MediaSegment`s into larger description windows, with `overlap_s` now able to span multiple preceding segments and pending windows flushed automatically before `End`.
- `TransportNode` and `WebSocketTransport` (`server=True`) now accept multiple concurrent peer connections and support `receive=(...)` (e.g. `receive=[MediaSegment]`) so a viewer can connect over WebSocket and receive forwarded `MediaSegment`s as well as graph events (`ToolRequest`, `ToolResponse`, `ContextUpdate`, `AgentResult`) without echoing back to the publisher.
- Optional shared-key authentication (disabled by default) on `TransportNode` / `WebSocketTransport` via `?token=...` / `?key=...` in the URL or `token=...`.
- `AgentNode(..., trigger=None, trigger_mode="any")`: choose what triggers the agent loop on `End` (`DetectionResult`, `VisionResult`, specific `VisionNode`(s), or requiring all with `trigger_mode="all"`), independent of which `VisionNode`s populate context; defaults to `VisionResult` when a `VisionNode` is in the graph and `DetectionResult` otherwise.
- `OllamaModel`, `GeminiModel`, and `AnthropicModel` in `visionloop.models` (alongside `OpenAIModel` and `HostedModel` for Qwen).
- `JevDetector` (TypeSafe Jev `/v1/systemone` API) and `TevDetector` (local `togethercomputer/Tev1-4B-experimental` or OpenAI-compatible API) in `visionloop.detection` (alongside `LayaDetector`, `YoloDetector`, and `OpenAIDetector`).

### Changed
- **Breaking:** `DetectionNode(detector=None, query=None, ...)` now takes `detector` first for consistency with `VisionNode(model, ...)` and `AgentNode(model, ...)` (the 1-argument shorthand `DetectionNode(["person"])` still defaults to `YoloDetector()`).
- **Breaking:** removed `ReleasedSegment`; `RingBuffer` is now a helper inside sender `TransportNode` instances rather than a graph `Node`. A sender `TransportNode` automatically detects if a `DetectionNode` is in the graph: if so, it buffers media in `RingBuffer` and waits for a positive `DetectionResult` before sending; otherwise it sends immediately. `Client` now uses `MediaSource ► DetectionNode ► TransportNode`.
- `MediaSource` and `Client` now default `chunk_s` to `1.0` s (configurable) so detection runs on shorter 1 s `MediaSegment`s with lower latency.

## 0.4.1 - 2026-12-28

### Changed
- Formatted codebase with `black` and added `black --check` to `make lint` and CI.
- Updated `README.md`, `CLAUDE.md`, `CONTRIBUTING.md`, and `docs/` (`examples.md`, `agent.md`, `development.md`) to reflect `EveryN`, `graph_tools`, `examples/reconfigure_graph/`, `Toolset.update` fields, and `black` formatting checks.

## 0.4.0 - 2026-12-27

### Added
- `AgentNode(..., graph_tools=False)` and `visionloop.agent.graph_tools()`: opt-in `list_nodes` and `configure_node` tools to enable/disable node filters (`Node.enabled`), switch `VisionNode` throttling (`EveryN`, `MinInterval`, `SkipIfBusy`, `none`), and update safe node settings at runtime, plus `examples/reconfigure_graph/agent.py`.
- `EveryN(n)` throttle in `visionloop.utils`.
- Added unit tests for graph reconfiguration, `EveryN` throttling, and local model/end-to-end checks (`tests/test_local_models.py`).

## 0.3.0 - 2026-12-27

### Added
- `Tool` / `Toolset` upgrades: async tool functions (`async def`), parallel execution via `asyncio.gather` in `AgentNode.respond()`, optional `timeout_secs`, hidden `ToolContext` injection, `@tool` decorator with Pydantic validation and auto-generated JSON Schema, `silent=True` / `ToolResult(data, run_llm=False)` to skip follow-up LLM turns, and phase-scoped toolsets (`Tool(..., phases=...)`, `AgentNode(..., phase=...)`).
- `Memory` & `ChromaMemory`: `get`, `update`, `delete`, upsert (`id=`), `where` metadata filters, `min_score`, `namespace`, and `ttl_s` expiration.
- `KVStore`: thread-safe, namespaced key-value / procedural store with TTL, optional JSON persistence, and `compact()`.
- `AgentNode`: `score_threshold` and `memory_namespace` for recall, XML-stripped recall queries via `Context.plain_text()`, non-blocking recall/session-save via `asyncio.to_thread`, and `Context(..., background_compact=True)` / `acompact()`.

### Fixed
- `AgentNode.respond()` now includes `id` on assistant `tool_calls` and `tool_call_id` + `name` on `role: "tool"` messages sent to the model.

### Changed
- **Breaking:** removed `VideoClip` and send `MediaSegment` as binary over `WebSocketTransport` (#11), with automatic reconnect (#12).

## 0.2.0 - 2026-12-26

### Added
- `StreamSource(..., overlap_s=...)`, `Chunker(..., overlap_s=...)`, `time_windows(..., overlap_s=...)`, and `MediaSegment.trim_s`: each window after the first can include up to `overlap_s` seconds from the previous window (both fragmented MP4 streams and regular MP4 files). Off by default (`0.0`).
- `VisionNode(..., overlap_s=...)`: each description also gets the last `overlap_s` seconds of the segment before it, so an action cut by a segment boundary is seen whole. Off by default.

## 0.1.0 - 2026-12-13

First release on PyPI. Developed inside the claudecam repository, then as its own repository.

### Changed
- **Breaking:** renamed from visiongraph to **visionloop**: the package (`import visionloop`), the PyPI distribution (`visionloop`), the repository (github.com/ggarber/visionloop), the `visionloop-client` command and the `VISIONLOOP_TRACE` / `VISIONLOOP_CACHE` environment variables (models are cached in `~/.cache/visionloop`).
- **Breaking:** `AgentNode(..., events=(VisionResult,))` chooses which results become context lines, and by default it is only `VisionResult`: the timeline has `<perception>` (and `<error>`) lines, no `<detection>` lines. Pass `events=(VisionResult, DetectionResult)` for the previous behaviour; an AgentNode without a `VisionNode` needs it. The default prompt template follows (`PROMPT_TEMPLATE` for vision only, `DETECTION_PROMPT_TEMPLATE` with detections), and `require_detection` counts a described segment as a detection when `DetectionResult` isn't in `events`.
- **Breaking:** `ObjectDetectionNode` is merged into `DetectionNode`. `DetectionNode(query, detector=None, ...)` takes a `Query` or object names (`"person, dog"`), defaults to `YoloDetector()`, and its `threshold` overrides the query's.

### Added
- `visionloop.__version__`.
- CI runs the examples end to end, lints with ruff, and builds the docs and the package. The docs are published on every change to `main`, and a `vX.Y.Z` tag publishes to PyPI.
