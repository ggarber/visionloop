"""ChromaMemory: a Memory in Chroma (https://www.trychroma.com), running in this process.

pip install visionloop. In memory when `path` is None, persistent in that folder
otherwise. Texts are embedded with Chroma's default model (all-MiniLM-L6-v2, ONNX on the CPU,
downloaded once into ~/.cache/chroma): no server and no API key.
"""

import threading
import uuid

from .base import Memory, MemoryItem


def _clean(metadata):
    """Chroma only stores str, int, float and bool values, and no empty dicts."""
    out = {}
    for k, v in (metadata or {}).items():
        if v is None:
            continue
        out[str(k)] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return out or None


class ChromaMemory(Memory):
    """`path`: a folder to keep the memory in (None: in memory only, gone with the process).
    `collection`: the collection's name (3-512 characters: letters, digits, `.`, `_`, `-`), so one
    folder can hold the memories of several agents. `embedding_function`: any Chroma embedding
    function (default: Chroma's own model). Thread-safe.

    Building it opens nothing: `prepare()` opens the store and downloads (once) and loads the
    embedding model; otherwise the first add or search does. A graph with an AgentNode that has
    this memory prepares it when it is built."""

    def __init__(self, path=None, collection="visionloop", embedding_function=None):
        try:
            import chromadb  # noqa: F401
        except ImportError as e:
            raise ImportError('ChromaMemory needs chromadb: pip install chromadb') from e
        self.path = path
        self.name = collection
        self.embedding_function = embedding_function
        self._client = None
        self._collection = None
        self._ready = False
        self._lock = threading.RLock()

    def _open(self):
        """The collection, opening the store the first time (no download: Chroma loads its default
        embedding model on the first text it embeds)."""
        if self._collection is None:
            with self._lock:
                if self._collection is None:
                    import chromadb

                    if self.embedding_function is None:
                        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

                        self.embedding_function = DefaultEmbeddingFunction()
                    self._client = (chromadb.PersistentClient(path=self.path) if self.path
                                    else chromadb.EphemeralClient())
                    self._collection = self._get_collection()
        return self._collection

    def _get_collection(self):
        return self._client.get_or_create_collection(
            self.name, metadata={"hnsw:space": "cosine"},   # score = 1 - cosine distance
            embedding_function=self.embedding_function)

    @property
    def client(self):
        self._open()
        return self._client

    @property
    def collection(self):
        return self._open()

    def prepare(self):
        """Opens the store, then downloads (once) and loads the embedding model by embedding one
        text. Idempotent and thread-safe."""
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            self._open()
            self.embedding_function(["visionloop"])
            self._ready = True

    def __len__(self):
        with self._lock:
            return self._open().count()

    def add(self, text, metadata=None):
        item_id = uuid.uuid4().hex
        with self._lock:
            self._open().add(ids=[item_id], documents=[text], metadatas=[_clean(metadata)])
        return item_id

    def search(self, query, k=5):
        with self._lock:
            collection = self._open()
            n = min(k, collection.count())
            if n <= 0 or not query:
                return []
            r = collection.query(query_texts=[query], n_results=n)
        return [MemoryItem(text, metadata or {}, round(1.0 - distance, 4), item_id)
                for item_id, text, metadata, distance in zip(r["ids"][0], r["documents"][0], r["metadatas"][0],
                                                             r["distances"][0], strict=False)]

    def clear(self):
        with self._lock:
            self._open()
            self._client.delete_collection(self.name)
            self._collection = self._get_collection()
