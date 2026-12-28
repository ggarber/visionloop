# Camera

Media gets into a graph in one of two ways, and results get out of it through subscriptions or a transport:

- **[MediaSource](#mediasource)**: a camera, a file or any ffmpeg input, recorded in chunks;
- **[StreamSource](stream.md#streamsource)**: bytes that arrive from somewhere else, such as an upload or a stream;
- **[TransportNode](transport.md)**: media and results to and from a graph in another process, and the [default client](client.md) built on it.

Both sources push `MediaSegment` events. A sender [TransportNode](transport.md) with a [DetectionNode](detection.md) in the graph holds them in its internal [RingBuffer](stream.md#ringbuffer) until something is detected.

## MediaSource

`MediaSource(device=None, source=None, chunk_s=1.0, fps=15, max_width=1280, realtime=True, input_args=None, workdir=None)` is a node that records the **default camera** with ffmpeg. Each **chunk** of `chunk_s` seconds (configurable, 1.0 by default for low latency) is pushed into the graph as soon as it's complete, as a `MediaSegment` with mode `REALTIME`. Every chunk is a standalone MP4 (H.264, no audio) that starts with a keyframe.

```python
camera = MediaSource()
graph = Graph([camera, DetectionNode(...), ...])
camera.start()        # once the graph is built
...
camera.stop()         # the last, shorter chunk is pushed too
graph.close()         # End, then every node is closed: the camera removes its chunk files
```

- **Camera input** depends on the platform:
    - **macOS:** avfoundation. `device` is an index or a name; the default is 0. The terminal needs camera access.
    - **Linux:** v4l2. `device` is an index or a `/dev/video*` path; the default is `/dev/video0`.
    - **Windows:** dshow. `device` is the camera's name, and it is required.
- **`source="video.mp4"`** records a file instead. With `realtime=True` (the default) it's read at its own speed, as if from a camera. The source ends by itself: `camera.finished` is set and `camera.wait()` returns.
- **`input_args`** replaces the input with any ffmpeg input, such as `["-i", "rtsp://..."]` or `["-f", "lavfi", "-i", "testsrc"]`.
- **`fps` and `max_width`** limit what is encoded.
- **Closing:** `graph.close()` calls the camera's `close()`, which stops ffmpeg if it's still running and removes its temporary folder. There is nothing else to clean up.
