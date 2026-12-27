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

    `add(text, metadata=None, *, id=None, namespace=None, ttl_s=None) -> id` stores or upserts a
    text; `search(query, k=5, *, where=None, min_score=None, namespace=None) -> [MemoryItem]`
    returns the `k` most relevant, best first; `get(id)`, `update(id, ...)`, `delete(id)` manage
    individual items; `clear()` forgets everything. Metadata values are strings, numbers or
    booleans. Implementations: ChromaMemory (in-process Chroma), or your own over any store
    (Qdrant, LanceDB, pgvector, a plain list...).

    Loading: the constructor only stores configuration. `prepare()` opens the store and downloads
    and loads its embedding model now (the AgentNode calls it when its graph is built); otherwise
    the first add or search does. Make it idempotent and thread-safe."""

    def prepare(self):
        """Opens the store and loads what it needs, now. Idempotent. No-op by default."""

    def add(self, text, metadata=None, *, id=None, namespace=None, ttl_s=None):
        raise NotImplementedError

    def get(self, id, *, namespace=None):
        raise NotImplementedError

    def update(self, id, text=None, metadata=None, *, namespace=None, ttl_s=None):
        raise NotImplementedError

    def delete(self, id, *, namespace=None):
        raise NotImplementedError

    def search(self, query, k=5, *, where=None, min_score=None, namespace=None):
        raise NotImplementedError

    def clear(self, *, namespace=None):
        raise NotImplementedError
