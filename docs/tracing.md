# Tracing

Set the **`TRACE`** environment variable (`1`, `true` or `yes`; `VISIONLOOP_TRACE` works too) to see everything that flows through a graph:

- every item **published** or **pushed**, with who produced it;
- every node that **handles** it, with how long it took, or how it failed.

```bash
TRACE=1 python examples/distributed/server.py
```

```
[server] push DetectionResult #0 movement (p=1.00) (from TransportNode(server))
[server] publish DetectionResult #0 movement (p=1.00) (by queue)
[server] publish ContextUpdate #0 line='<detection start="00:00" end="00:04" mode="realtime">movement (p=1.00)</detection>' (by AgentNode)
[server]   TransportNode(server) handled ContextUpdate (0.0 ms)
[server]   AgentNode handled DetectionResult (0.2 ms)
```

- **Reading the lines:**
  - `push` lines are items handed to the graph from outside its thread: a `MediaSource`, a `StreamSource`, a `TransportNode`, or your code. `push End (from the graph)` is `graph.end()` or `close()`.
  - `publish Begin (by the graph)` and `publish End (by the graph)` start and end the stream.
  - `publish … (by queue)` is when the graph takes a pushed item off its queue.
  - `publish … (by <node>)` is a node publishing while it handles something.
- **Order:** handlers run depth first, so a node's `handled` line comes after everything it published (also what it published without awaiting, which is dispatched when it returns). For an `async def` handler the time is until it finished, awaits included.
- **Graph name:** the first part, `[server]`, is the graph's `name`, so two graphs in one process can be told apart.
- **Where it goes:** the logger is `visionloop.trace` at level INFO. If the app hasn't configured logging, tracing writes to stderr on its own.
- **In code:** `Graph(nodes, trace=True)` turns it on for one graph regardless of the variable.
