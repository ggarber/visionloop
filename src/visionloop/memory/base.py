from dataclasses import dataclass, field


@dataclass
class MemoryItem:
    """One thing a Memory returned: its `text`, the `metadata` it was stored with, a `score` (higher is
    more relevant; for ChromaMemory the cosine similarity, at most 1) and its `id`."""
    text: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0
    id: str = ""


class Memory:
    """What an agent remembers across sessions: texts it can search by meaning.

    `add(text, metadata=None) -> id` stores a text; `search(query, k=5) -> [MemoryItem]` returns the
    `k` most relevant, best first; `clear()` forgets everything. Metadata values are strings,
    numbers or booleans. Implementations: ChromaMemory (in-process Chroma), or your own over any
    store (Qdrant, LanceDB, pgvector, a plain list...).

    Loading: the constructor only stores configuration. `prepare()` opens the store and downloads
    and loads its embedding model now (the AgentNode calls it when its graph is built); otherwise
    the first add or search does. Make it idempotent and thread-safe."""

    def prepare(self):
        """Opens the store and loads what it needs, now. Idempotent. No-op by default."""

    def add(self, text, metadata=None):
        raise NotImplementedError

    def search(self, query, k=5):
        raise NotImplementedError

    def clear(self):
        raise NotImplementedError
