# VisionNode

The `VisionNode` describes what happens in a clip, with a [model](models.md). By default it only runs on segments where the detector found something.

```python
from visionloop.models import HostedModel
from visionloop.vision import VisionNode

model = HostedModel()          # or OpenAIModel(...), or any Model; the AgentNode can share it
VisionNode(model, "You describe security camera footage precisely and briefly. "
                  "Describe what the people do, in at most 2 sentences.")
```

`VisionNode(model, system_prompt, *, max_new_tokens=200, max_frames=32, max_px=448, only_detected=True, skip_if_busy=True, throttle=None, overlap_s=0.0, window_s=0.0, prompt_template=..., segment_template=..., mode_hints=None)`

- **One prompt.** `system_prompt` is the only prompt you write: what to look at and how to describe it. It follows Pipecat's approach to its LLM step: one system instruction, and the rest comes from the context. Here the context is the clip, so the user message is built for you.
- **Input:** each `DetectionResult`, with its decoded `MediaSegment` (`detection.segment`, holding the frames the `DetectionNode` decoded). With `only_detected` (the default) it skips detections that found nothing.
- **Frames:** at most `max_frames` evenly spaced frames, longest edge at most `max_px`, go to `model.describe(frames, fps, system_prompt, prompt, max_new_tokens)`.
- **The user message** is the frames, then where the clip is and what the detector found:

        This clip is 00:10-00:14 of a longer recording (live video).
        An object detector checked this clip:
        Detected in a 4.0s clip: person (p=0.91).

- **`max_new_tokens`** can be a number or `{mode: number}`, so live (`REALTIME`) windows can be kept shorter to keep up.
- **Output:** a `VisionResult`, and `vision_s` and `vision_tokens` in the segment's timings.
- **Preparing:** `Graph(...)` calls the node's `prepare()`, which prepares the model (a `HostedModel` downloads and loads Qwen then). See [Concepts](concepts.md#preparing-the-models).

Put the VisionNode **after** the `AgentNode` in the graph: the agent records each detection right away, then adds the description when it arrives.

## In the background

Describing takes seconds of model time, more than a live segment lasts. So the VisionNode doesn't make the graph wait:

1. On a detected segment, it picks the frames and builds the prompt (reading `system_prompt` then, so a change applies from the next segment on), starts `model.describe` on a worker thread (`asyncio.to_thread`) as a task the graph tracks (`node.track(...)`), and returns.
2. The graph goes on: the next segments are decoded and detected, and the `AgentNode` records their detections, while the description runs.
3. When it's done, the `VisionResult` is published. It is queued like a `push`, so it may come after later segments' detections; the `AgentNode` puts it on the right segment's line anyway (lines are kept per segment, in media order).
4. **`End` waits for it.** `graph.end()` and `close()` wait for every description in progress, and handle the `VisionResult` events, before `End` is published. So the `AgentNode`'s answer includes the last description.

If the description fails, an `Error` for that segment is published, as for a handler. `graph.cancel()` drops a description in progress.

The model must be thread-safe: `describe` runs on a worker thread while the `AgentNode` (or a detector sharing the model) may call it on the graph's thread. `HostedModel` and `OpenAIModel` are; `HostedModel` lets one generation run at a time, so the two take turns on the GPU.

## Skipping while busy

With `skip_if_busy=True` (the default), a detected segment that arrives while the previous description is still in progress is **skipped**: it gets no `<perception>` line in the agent's timeline (only its `<detection>` line, if the AgentNode takes `DetectionResult`). The node logs a warning (logger `visionloop.vision.node`) and counts it in `node.skipped`:

```
WARNING:visionloop.vision.node:VisionNode skipped segment #2 (00:08-00:12): still describing segment #1 (00:04-00:08)
```

That keeps a live stream from piling up descriptions the model can't keep up with: the next one starts with the newest detected segment once the model is free.

- **Describe every segment:** `VisionNode(model, prompt, skip_if_busy=False)`. Descriptions still run in the background (with a `HostedModel` they take turns on the GPU), and `End` waits for all of them; on a slow model they lag further and further behind live video.
- **Another rule:** `throttle=` takes any [throttle](utils.md) and replaces `skip_if_busy`: `throttle=MinInterval(10)` describes at most one segment every 10 s, or write your own `Throttle` (e.g. skip only live segments). The warning then names the throttle: `VisionNode skipped segment #5 (00:20-00:24): throttled by MinInterval(10s) (last described: segment #3 (00:12-00:16))`.

## Grouping and overlapping segments

With short camera chunks (such as the default `1.0` s), detection still runs on every `MediaSegment` right away, while `VisionNode` can group consecutive segments into a larger window (`window_s`) and/or prepend frames from before the window (`overlap_s`):

```python
VisionNode(model, prompt, window_s=4.0, overlap_s=1.0)
```

- **`window_s`**: when `> 0`, once a segment triggers a description, consecutive contiguous segments of the same mode are buffered until their combined span reaches `window_s` seconds (or a gap, mode change, or `End` flushes the buffer). This lets you keep fast 1 s detection while calling the VLM only once every `window_s` seconds.
- **`overlap_s`**: prepends up to `overlap_s` seconds of frames from contiguous preceding segments (whether detected, described, or skipped) as long as there is no gap larger than `OVERLAP_GAP_S` (0.5 s); `max_frames` caps the combined frames (evenly spaced), and `fps` covers both.
- `{start}` in the user message moves back by the overlap (`This clip is 00:02-00:08 ...`), and the segment's timings get `vision_overlap_s`.
- The cost: more frames per description, so each takes longer.

!!! note "Advanced: the user message's templates"
    The text after the frames is `prompt_template` filled with `{segment}` and `{detection_summary}`; `{segment}` is `segment_template` filled with the segment's `{start}`, `{end}` and `{mode_hint}` (from `mode_hints`, `{mode: text}`). The defaults are `PROMPT_TEMPLATE`, `SEGMENT_TEMPLATE` and `MODE_HINTS` in `visionloop.vision.node`. Change them only to reword that context (e.g. in another language); instructions belong in the system prompt.
