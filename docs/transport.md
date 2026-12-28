# Transport

A `TransportNode` connects a graph to a graph in **another process**, so the nodes of one agent can run where they fit best. For example, a camera decodes the media and detects objects, and a server describes the clips and plans with a model.

```
client (camera)                                        server
StreamSource ► DetectionNode ► Transport ═══ Transport ► AgentNode (context, tool loop)
                                              ▲                │
                                              └── ContextUpdate, ToolResponse, AgentResult ◄┘
```

## One node, both sides

The same node is used on both ends. `server=True` only means it listens for the peer instead of connecting to it:

```python
from visionloop.transport import TransportNode

# client: send detections and the end of the stream
link = TransportNode("ws://server:8765", send=[DetectionResult, End])

# server: send the results back
link = TransportNode("ws://0.0.0.0:8765", server=True, send=[ContextUpdate, ToolResponse, AgentResult])
```

- **Sending:** data of the types in `send` that is published in the graph is sent to the peer(s).
- **Requesting (`receive`):** a client can pass `receive=[MediaSegment, ...]` to request types from the server (such as `MediaSegment` events received in the server's graph, even when the server's `send` doesn't list them).
- **Multiple peers:** a `server=True` `TransportNode` accepts multiple concurrent WebSocket connections. When one peer sends a segment or event, it is pushed into the server's graph and forwarded to any other connected peer that wants it (via `send` or `receive`), never echoed back to the sender. Both connections receive events published in the server's graph (such as `ContextUpdate`, `ToolRequest`, `ToolResponse`, `AgentResult`).
- **Receiving:** data the peer sends is **pushed into the graph**, so local nodes handle it like their own. A server's `AgentNode` gets the client's `DetectionResult` events and adds them to its context. Received items are **never sent back**, so both sides can forward the same types without echoing.
- **`End`:** the peer's isn't pushed: each graph publishes its own. It sets `link.ended`, and the receiving side ends its graph when it wants to: `graph.close()` (or `graph.end()`) then publishes its own `End`, so its `AgentNode` answers once. `Begin` is never sent.
- **`link.wait(AgentResult, timeout)`** returns the first item of that type received from the peer, even after the local graph has closed. `link.received(Type)` lists everything received so far.
- **`on_receive=callback`** is called with everything received, on the transport's thread, e.g. to print the server's answers on a client.
- **`link.wait_connected(timeout)`** waits for the peer.
- **Closing:** `graph.close()` calls the link's `close()`, which sends what is still queued, then disconnects and removes the media files received from the peer.

## Ending a stream on both sides

The side that waits for an answer must not close its link before the answer arrives, so it ends its graph first and closes it later:

```python
# client
graph.end()                                   # End goes to the server; the link stays open
response = link.wait(AgentResult, timeout=60)    # the server's answer comes back
graph.close()                                 # now disconnect and remove the temporary files

# server
link.ended.wait()                             # the client's End arrived
graph.close()                                 # End: the AgentNode answers, the AgentResult is sent, then the link closes
```

## Media travels too

Every built-in data type has a codec (`visionloop/transport/codec.py`):

| type | sent as |
|---|---|
| `MediaSegment` | sent as a **binary** frame (4-byte header length + JSON metadata header + raw media bytes, not base64). A segment cut by time out of a regular mp4 is re-encoded to just its part. The receiver writes it to a temporary file |
| `DetectionResult`, `VisionResult`, `ContextUpdate`, `Error` | their fields, and their `segment` rebuilt from its metadata (index, mode, start, end, timings), without the media or frames |
| `ToolRequest`, `ToolResponse`, `AgentResult`, `End` | their fields (`End` carries the name of the graph that ended) |

So the split can happen anywhere in the graph:
- send segments, and the server does everything;
- send detections, and the camera keeps the video.

Your own data types travel once registered:

```python
from visionloop.transport import register, send_as

register(MyEvent)                                   # a dataclass with JSON-friendly fields
register(MyFrame, encode=lambda f: {...}, decode=lambda data, ctx: MyFrame(...))
send_as(MyWrapper, lambda w: w.segment)              # sent as another registered type
```

When a sender `TransportNode(..., send=[MediaSegment, ...], buffer_s=8.0, idle_s=15.0)` is in a graph that contains a `DetectionNode`, it automatically uses an internal [`RingBuffer`](stream.md#ringbuffer) to buffer `MediaSegment` events and wait for a positive `DetectionResult` before sending; if no `DetectionNode` is in the graph, it sends `MediaSegment` events immediately.

The wire name of a type is its class name, so both sides must run the same version of the library: a segment travels as `MediaSegment` (it was `InputVideoSegment` before VisionLoop renamed it), and the end of the stream as `End`.

## Transports

| URL | transport |
|---|---|
| `ws://host:port`, `wss://…` | `WebSocketTransport`: JSON text frames and binary `MediaSegment` frames over WebSocket; `server=True` accepts multiple peers, and clients reconnect automatically with exponential backoff (`reconnect=True` by default, `reconnect=False` to disable). Optional shared-key auth (disabled by default) via `?token=…` / `?key=…` in the URL or `token=…` |
| — | `memory_pair()`: two ends in one process, for tests |

The node takes a URL or a `Transport` object. Other transports, such as WebRTC data channels or MQTT, implement the same four methods (`start`, `send`, `wait_connected`, `close`) and are picked by URL scheme in `open_transport`.

## Examples

- [The default client](client.md): a camera that sends the video around each detection, from the command line or as a class.
- [`examples/`](examples.md): a `client.py` and a `server.py` for each example. In `distributed/`, the client detects objects and the server plans with them in its context.
