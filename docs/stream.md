# Stream

Media that arrives as bytes (an upload, a live stream) goes into a graph through a `StreamSource`. Either way, from a [camera](camera.md) or a stream, the graph sees `MediaSegment`s: pieces of media (video, and audio when the stream has it) that decode themselves into frames. A `RingBuffer` holds them back until something is detected.

## StreamSource

`StreamSource(graph, buffered_s=None, batch_s=10.0, realtime_s=4.0, min_s=1.0, workdir=None, overlap_s=0.0)` turns an incoming stream into `MediaSegment`s and pushes them into the graph.

- **Fragmented MP4** (a live stream or a chunked upload): `feed(bytes)` as the data arrives. Each window is cut **as soon as it is complete**, written as a small standalone fMP4 (init segment and its fragments), and pushed. `feed` is cheap enough to call on an event loop.
- **Regular mp4**: it can't be cut while it arrives. `end(path)` cuts it by time once complete.
- **`buffered_s`**: how many seconds at the start were recorded earlier (a camera's ring buffer). Fragments before that are `BATCH` and grouped into `batch_s` windows; later ones are `REALTIME` and grouped into shorter `realtime_s` windows. `None` means everything is batch.
- **`overlap_s`**: when `> 0`, each window after the first includes up to `overlap_s` seconds from the previous window (for example, two 4 s chunks with `overlap_s=2.0` produce `0-4` s and `2-8` s).
- Windows follow the **stream's own timestamps** (each fragment's `tfdt`), not when the bytes arrived. A tail shorter than `min_s` is merged into the window before it.
- **It belongs to the graph.** It isn't a node, but it registers with the graph (`graph.on_close`), so `graph.close()` (or `cancel()`) removes its temporary folder.

```python
source = StreamSource(graph, buffered_s=5.0)
for chunk in incoming_bytes:
    source.feed(chunk)
source.end("/path/to/the/whole/upload.mp4")   # the stream ended
graph.close()                                  # End, the answer, then the windows' folder is removed
```

## MediaSegment and `segment.decode()`

A `MediaSegment` has an `index`, a `mode` (`BATCH` for recorded media, `REALTIME` for live), `start_s` and `end_s` in seconds of the stream, the file, and per-node `timings`.

`seg = await segment.decode(fps=2.0, max_count=32, max_px=512)` decodes its video into evenly spaced frames, populating `frames`, `times`, `duration_s` and `fps` on the returned `MediaSegment`. It's a coroutine: call it from an `async def` handler (or `asyncio.run(...)` outside a graph).

- **ffmpeg runs in a worker thread** (`asyncio.to_thread`). The graph still waits for it before the next subscriber or item: decoding never overlaps other work in the graph.
- **Decoded once per set of options.** The decoded frames are kept on the segment: every node that asks for the same `fps`, `max_count` and `max_px` gets the same `MediaSegment`, and callers awaiting it at the same time share one decode. A failure (`DecodeError`, a `ValueError`) is kept too and raised to every caller; in a graph it becomes an `Error`.
- **Long segments get fewer frames per second**, so a clip never exceeds `max_count`. The longest edge is at most `max_px`.
- **Timings:** each decode records `queued_s` (from when the segment was complete to the start of the decode) and `decode_s` in the segment's `timings`, and fills in `end_s` if it wasn't known.
- **Files are left in place** while the graph runs. Whoever created a segment removes its file when the graph closes: the `StreamSource`, the `MediaSource`, or the `TransportNode` for segments received from a peer. (A `RingBuffer` deletes the segments that drop out of its buffer.)
- **Memory:** the clip lives as long as the segment does.

The `DetectionNode` decodes each segment this way and sets `detection.segment` to the decoded `MediaSegment` (with `.frames`).

Helpers in `visionloop.media`: `extract(path, ...)` to decode a file, `pick(clip, n)` for `n` evenly spaced frames, `contact_sheet(frames, cell)` to tile frames into one image, `duration(path)`.

## RingBuffer

`RingBuffer(buffer_s=8.0, idle_s=15.0, trigger=True, delete=True)` keeps the last seconds of media and lets it through **only around detections**. This is what a camera does so it doesn't send everything.

- **While idle**, it stores every `MediaSegment`, keeping `buffer_s` seconds before the newest one. Older segments drop out, and their files are deleted.
- **On a `DetectionResult` with `detected=True`** (from a detection node later in the graph), it publishes the stored segments as `ReleasedSegment`s, oldest first, with mode **`BATCH`**. Then it publishes the detected segment and every new one as it arrives, with mode **`REALTIME`**.
- **After `idle_s` seconds without a detection**, it stops and stores again. With `idle_s=None` it never stops once triggered.
- **`trigger=False`** releases everything as it arrives.
- **On `End`**, and when the graph closes, it deletes the files it still holds.

```python
ring = RingBuffer()                     # the last 8 s, until 15 s without a detection
graph = Graph([camera, ring, DetectionNode(["person"]),
               TransportNode("ws://server:8765", send=[ReleasedSegment, End])])
```

- **Put it before the detection node**, so it stores a segment before the detection for that segment arrives.
- **Released segments are their own type** (`ReleasedSegment`, wrapping the segment) so a `TransportNode` can send just those. The peer receives a plain `MediaSegment`.
- **Files:** with `delete=True`, a released segment's file is deleted when the next segment arrives (it has been sent by then).

This is the chain of the [default client](client.md).
