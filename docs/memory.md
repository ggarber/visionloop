# Memory

An `AgentNode` forgets everything when its graph closes: its [context](agent.md#context) is one stream's. Memory is what it keeps **across sessions**: facts it learned, what happened yesterday. VisionLoop gives you two ways to add it, and they combine:

| | built-in `memory=` | memory with tools |
|---|---|---|
| what | a [`Memory`](#the-memory-interface): texts searched by meaning (a vector store, e.g. [Chroma](https://www.trychroma.com)) | your own [`Tool`](agent.md#tools) functions over any store: a JSON file, SQL, an HTTP API |
| reading | **automatic**: the best matches are put in the prompt before the model answers, and the model can search with `recall` | the model decides when to read (`get_fact`), or you put the facts in the prompt yourself |
| writing | the model calls `remember`; `remember_session=True` stores each session | the model calls your tools |
| lookup | by meaning ("a person with a dog" finds "a man walked his dog") | exact keys or your own queries |

## Built-in memory

```bash
pip install visionloop     # Chroma, in-process; its embedding model is downloaded once (~80 MB)
```

```python
from visionloop.agent import AgentNode
from visionloop.memory import ChromaMemory

memory = ChromaMemory("memory/")      # a folder; ChromaMemory() keeps it in memory only
agent = AgentNode(model, "You watch the front door.",
                  memory=memory, recall_k=5, memory_tools=True, remember_session=True)
```

`AgentNode(model, ..., memory=None, recall_k=5, memory_tools=True, remember_session=False, recall_chars=1500, score_threshold=None, memory_namespace=None, kv=None)`:

- **Recall.** On `End`, before the tool loop, the node searches the memory off the event loop (`asyncio.to_thread`) using `context.plain_text()[-recall_chars:]` (with XML tags stripped so tag syntax doesn't dilute embeddings), filters out items below `score_threshold` (if set), and puts up to `recall_k` items in the user message, after the timeline, in the same tagged format (the system prompt stays the one prompt you wrote):

    ```
    Timeline of the video, in time order. Each time window has a <detection> line (...)
    <timeline>
    <detection start="00:04" end="00:08" mode="realtime">person (p=0.93)</detection>
    </timeline>

    Memories from earlier sessions that may be relevant:
    <memories>
    <memory time="2026-11-27T09:02:11+00:00">The person who comes around 9 is the postman.</memory>
    <memory time="2026-11-26T18:40:03+00:00">Session answer: A delivery at the door. What happened: ...</memory>
    </memories>
    ```

    A template with `{memories}` puts the block there instead. `node.recalled` lists the items of the last prompt. If the search fails, the node logs it and answers without memories.
- **Tools.** With `memory_tools` (the default), two tools are added to `node.tools`: `remember(text)` stores a fact (metadata `kind: "fact"`, `time`), and `recall(query)` returns the matching items, so the model can look up more than what was recalled. A tool of yours with the same name is kept.
- **Sessions.** With `remember_session=True`, once the node has answered it stores one item for the session: its answer and the timeline (the summary of compacted windows and the recent lines, cut at 2,000 characters), with metadata `kind: "session"`, `time` and `graph` (the graph's name). The next sessions recall it like any other item.
- **Without `memory`** nothing changes: no search, no tools, the same prompt as before.

### ChromaMemory

`ChromaMemory(path=None, collection="visionloop", embedding_function=None)` keeps the memory in [Chroma](https://www.trychroma.com), an open-source vector database, **running in this process**: no server, no API key.

- **`path`**: a folder, so the memory survives restarts; `None` keeps it in memory, gone with the process.
- **`collection`**: one folder can hold several agents' memories, one collection each (3 to 512 letters, digits, `.`, `_` or `-`).
- **`embedding_function`**: any Chroma embedding function. The default is Chroma's own model (all-MiniLM-L6-v2, ONNX on the CPU), downloaded once into `~/.cache/chroma`.
- **Loading:** `ChromaMemory()` opens nothing. `prepare()` opens the store and downloads and loads the embedding model; the `AgentNode` calls it when its graph is built, and otherwise the first `add` or `search` does it.
- **Scores** are the cosine similarity of the query and the item (higher is closer, at most 1).
- `len(memory)` counts the items; `memory.clear()` forgets them all.

### The Memory interface

Any store works if it implements `visionloop.memory.Memory`:

| method | does |
|---|---|
| `add(text, metadata=None, *, id=None, namespace=None, ttl_s=None) -> id` | stores or upserts a text; metadata values are strings, numbers or booleans |
| `get(id, *, namespace=None) -> MemoryItem | None` | fetches an item by id |
| `update(id, text=None, metadata=None, *, namespace=None, ttl_s=None) -> bool` | updates text and/or metadata in place |
| `delete(id, *, namespace=None) -> bool` | removes an item by id |
| `search(query, k=5, *, where=None, min_score=None, namespace=None) -> [MemoryItem]` | the `k` most relevant items, best first: `MemoryItem(text, metadata, score, id)` |
| `clear(*, namespace=None)` | forgets everything (or one namespace) |
| `prepare()` | optional: opens the store and loads what it needs now (no-op by default); the `AgentNode` calls it when its graph is built |

### KVStore (key-value & procedural learnings)

`visionloop.memory.KVStore(path=None)` is a thread-safe, namespaced key-value store with optional TTL (`ttl_s`), atomic JSON file persistence (`path`), and `compact(summarize_fn, *, namespace="default", max_items=20)` for bounded procedural learnings.

Qdrant, LanceDB, pgvector or a hosted service can sit behind it. The smallest one, with no embeddings at all:

```python
from visionloop.memory import Memory, MemoryItem

class ListMemory(Memory):
    """Keeps texts in a list; an item scores one point per word of it (over 3 letters) in the query."""

    def __init__(self):
        self.items = []

    def add(self, text, metadata=None):
        self.items.append(MemoryItem(text, dict(metadata or {}), 0.0, str(len(self.items))))
        return self.items[-1].id

    def search(self, query, k=5):
        q = query.lower()
        scored = [(sum(w.strip(".,") in q for w in i.text.lower().split() if len(w) > 3), i) for i in self.items]
        return [MemoryItem(i.text, i.metadata, float(s), i.id) for s, i in sorted(scored, key=lambda x: -x[0]) if s][:k]

    def clear(self):
        self.items = []

agent = AgentNode(model, "You watch the front door.", memory=ListMemory())
```

## Memory with tools

No `Memory` at all: give the model tools that read and write a store, and it decides when to use them. This one keeps facts by key in a JSON file:

```python
import json

from visionloop.agent import AgentNode, Tool


class FactStore:
    """Facts by key in a JSON file, as tools for an AgentNode."""

    def __init__(self, path):
        self.path = path

    def load(self):
        try:
            with open(self.path) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def save(self, facts):
        with open(self.path, "w") as f:
            json.dump(facts, f, indent=1)

    def remember_fact(self, args):
        facts = self.load()
        facts[args["key"]] = args["value"]
        self.save(facts)
        return {"stored": args["key"]}

    def get_fact(self, args):
        return {"key": args["key"], "value": self.load().get(args["key"])}

    def list_facts(self, args):
        return {"keys": sorted(self.load())}

    def tools(self):
        key = {"type": "string", "description": "A short name for the fact, e.g. front_door_visitor."}
        return [
            Tool("remember_fact", "Store or replace a fact by key.",
                 {"type": "object", "properties": {"key": key, "value": {"type": "string"}},
                  "required": ["key", "value"]}, self.remember_fact),
            Tool("get_fact", "Read a fact by key.",
                 {"type": "object", "properties": {"key": key}, "required": ["key"]}, self.get_fact),
            Tool("list_facts", "List the keys of every fact.", {"type": "object", "properties": {}}, self.list_facts),
        ]

    def prompt(self):
        """The known facts, for the system prompt."""
        facts = self.load()
        return "\n".join("- %s: %s" % (k, v) for k, v in sorted(facts.items())) or "(none yet)"


store = FactStore("facts.json")
agent = AgentNode(model, "You watch a camera. Known facts:\n" + store.prompt(),   # read when the session starts
                  toolset=store.tools())
```

- **Putting facts in the prompt:** here the known facts go in the system prompt when the node is built, once per session. For facts that change during a stream, a node of your own can add them to the [context](agent.md#context) (`agent.context.add(segment, text)` writes an `<observation>` line), or the model calls `get_fact` / `list_facts` itself.
- **At runtime:** tools can also be added while the agent runs, `agent.tools.add(Tool(...))`, e.g. once a user signs in (see [changing tools at any time](agent.md#changing-tools-at-any-time)).
- **Any backend:** the functions can call SQL, a key-value store, or the HTTP API of your app.

**Combining both:** pass `memory=` for recall by meaning and `toolset=` with your exact-key tools; the model gets `remember`, `recall` and yours.

## Examples

[`examples/memory/`](https://github.com/ggarber/visionloop/tree/main/examples/memory) runs two sessions of a test video, without a GPU or an API key:

```bash
pip install visionloop
python examples/memory/vector.py      # ChromaMemory: the second session recalls the first
python examples/memory/facts.py       # tools over a JSON file: the second session reads the fact back
```

```
session monday | memories stored: 0
  tool    remember {'text': 'Movement in the second half of the video means the test pattern.'} -> {'remembered': True, ...}
  answer  Noted for next time.
session tuesday | memories stored: 2
  answer  Movement again; 2 memories recalled.
  recalled (score 0.83): Session answer: Noted for next time. What happened: <detection start="00:00" ...
  recalled (score 0.29): Movement in the second half of the video means the test pattern.
```
