# MediaSegment and RingBuffer

From a [camera](camera.md) or a file, the graph sees `MediaSegment` events: pieces of media (video, and audio when available) that decode themselves into frames. A `RingBuffer` holds them back until something is detected.

## MediaSegment and `segment.decode()`

A `MediaSegment` has an `index`, a `mode` (`BATCH` for recorded media, `REALTIME` for live), `start_s` and `end_s` in seconds of the stream, the file, and per-node `timings`.

`seg = await segment.decode(fps=2.0, max_count=32, max_px=512)` decodes its video into evenly spaced frames, populating `frames`, `times`, `duration_s` and `fps` on the returned `MediaSegment`. It's a coroutine: call it from an `async def` handler (or `asyncio.run(...)` outside a graph).

- **ffmpeg runs in a worker thread** (`asyncio.to_thread`). The graph still waits for it before the next subscriber or item: decoding never overlaps other work in the graph.
- **Decoded once per set of options.** The decoded frames are kept on the segment: every node that asks for the same `fps`, `max_count` and `max_px` gets the same `MediaSegment`, and callers awaiting it at the same time share one decode. A failure (`DecodeError`, a `ValueError`) is kept too and raised to every caller; in a graph it becomes an `Error`.
- **Long segments get fewer frames per second**, so a clip never exceeds `max_count`. The longest edge is at most `max_px`.
- **Timings:** each decode records `queued_s` (from when the segment was complete to the start of the decode) and `decode_s` in the segment's `timings`, and fills in `end_s` if it wasn't known.
- **Files are left in place** while the graph runs. Whoever created a segment removes its file when the graph closes: the `MediaSource`, or the `TransportNode` for segments received from a peer. (A `RingBuffer` deletes the segments that drop out of its buffer.)
- **Memory:** the clip lives as long as the segment does.

The `DetectionNode` decodes each segment this way and sets `detection.segment` to the decoded `MediaSegment` (with `.frames`).

Helpers in `visionloop.media`: `extract(path, ...)` to decode a file, `pick(clip, n)` for `n` evenly spaced frames, `contact_sheet(frames, cell)` to tile frames into one image, `duration(path)`.

## RingBuffer

`RingBuffer(buffer_s=8.0, idle_s=15.0, trigger=True, delete=True)` is a helper used internally by a sender `TransportNode` when a `DetectionNode` is in the graph. It keeps the last seconds of media and lets it through **only around detections** so a camera doesn't send everything.

- **While idle**, it stores every `MediaSegment`, keeping `buffer_s` seconds before the newest one. Older segments drop out, and their files are deleted.
- **On a `DetectionResult` with `detected=True`**, it releases the stored segments, oldest first, with mode **`BATCH`**, followed by the detected segment and every new one as it arrives, with mode **`REALTIME`**.
- **After `idle_s` seconds without a detection**, it stops and stores again. With `idle_s=None` it never stops once triggered.
- **Automatic gating in `TransportNode`:** when a sender `TransportNode(..., send=[MediaSegment, End], buffer_s=8.0, idle_s=15.0)` is in a graph with a `DetectionNode`, it enables `RingBuffer` automatically and waits for a `DetectionResult` before sending. If there is no `DetectionNode` in the graph, it sends every `MediaSegment` immediately.

```python
graph = Graph([camera, DetectionNode(["person"]),
               TransportNode("ws://server:8765", send=[MediaSegment, End], buffer_s=8.0, idle_s=15.0)])
```

- **Files:** with `delete=True`, a released segment's file is deleted when the next segment arrives (it has been sent by then), and remaining buffered files are deleted on `End` or `close()`.

This is the chain of the [default client](client.md).
