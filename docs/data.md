# Data

Everything that travels through a graph is an **event**: a dataclass that inherits from `Event`, in `visionloop.data` and re-exported from `visionloop`.

## Event

`Event` has one field, **`source`**: who published the event. It's there for debugging (the [trace](tracing.md) prints it) and to avoid loops.

| published by | `source` |
|---|---|
| a node (`self.publish(event)`) | that node |
| `graph.push(event, source=x)` | `x`: e.g. the `MediaSource` or `StreamSource` that cut the segment |
| a `TransportNode`, for what the peer sent | that `TransportNode` |
| the graph itself (`Begin`, `End`, `Error`) | the `Graph` |
| the app, with `graph.push(event)` or `graph.publish(event)` from outside | `None` |

- It's set once, by the first publish or push, and kept if it was set already.
- It's keyword-only, and left out of `repr` and equality.
- It **never travels**: the transport codec doesn't send it, and on the receiving side it's the `TransportNode`.
- **A node never receives the events it published itself.** That's how a `TransportNode` that both sends and receives a type doesn't echo what it received, and why a node that republishes a type it subscribes to doesn't loop.

The graph only carries events: pushing or publishing anything else raises `TypeError`. Your own types are dataclasses that inherit from `Event`:

```python
from dataclasses import dataclass
from visionloop import Event

@dataclass(eq=False)
class PersonCount(Event):
    count: int
    segment: object = None
```

## Built-in events

| type | published by | what |
|---|---|---|
| `Begin` | the graph, once, first | the stream starts: `graph` (its name), `started_at` (wall-clock time) |
| `MediaSegment` | `media.MediaSource`, `media.StreamSource`, a `TransportNode` (or you) | a piece of media: `index`, `mode` (`BATCH` for recorded media, `REALTIME` for live), `start_s`, `end_s`, `trim_s` (leading overlap seconds to skip on decode), the file, per-node `timings`. `await segment.decode()` gives its frames |
| `ReleasedSegment` | `media.RingBuffer` | a segment let through around a detection (`segment`, mode `BATCH` for stored ones, `REALTIME` for live). A TransportNode sends it as a plain `MediaSegment` |
| `VideoClip` | `MediaSegment.decode()`, published by `detection.DetectionNode` | the segment's frames (PIL images), sampled once and shared by every model, with their times |
| `DetectionResult` | `detection.DetectionNode` | `label_probabilities`, `detected`, `probability`; `segment`, the `MediaSegment` it was detected in (always set), and `clip`, its frames; helpers `objects()`, `short()`, `summary()` |
| `VisionResult` | `vision.VisionNode` | the model's `text` for `segment` (always set: the same object as `detection.segment`), and the `detection` |
| `ContextUpdate` | `agent.AgentNode` | a context line for a segment (published again when the line changes) |
| `ToolRequest` / `ToolResponse` | `agent.AgentNode` | each tool call, before and after it runs |
| `AgentResult` | `agent.AgentNode` | the final answer (`text`) and the tool calls (`tool_calls`), once the stream ended, with `stats` |
| `End` | the graph, once, from `graph.end()` or `graph.close()` | no more input: after every item queued before it. Its `graph` is the name of the graph that ended |
| `Error` | the graph | a handler raised |

Only the graph publishes `Begin` and `End` (see [the lifecycle](concepts.md#lifecycle)); pushing or publishing one raises `TypeError`.

Times in the data are **seconds of media from the start of the stream**. `fmt_time(s)` formats them as `mm:ss`.
