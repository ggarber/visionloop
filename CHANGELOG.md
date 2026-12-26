# Changelog

All notable changes to visionloop (`pip install visionloop`). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor version may break the API).

## Unreleased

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
