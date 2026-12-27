"""ChromaMemory: a Memory in Chroma (https://www.trychroma.com), running in this process.

pip install visionloop. In memory when `path` is None, persistent in that folder
otherwise. Texts are embedded with Chroma's default model (all-MiniLM-L6-v2, ONNX on the CPU,
downloaded once into ~/.cache/chroma): no server and no API key.
"""

import threading
import time
import uuid

from .base import Memory, MemoryItem

_NS_KEY = "_namespace"
_EXP_KEY = "_expires_at"


def _clean(metadata, *, namespace=None, ttl_s=None):
    """Chroma only stores str, int, float and bool values, and no empty dicts."""
    out = {}
    for k, v in (metadata or {}).items():
        if v is None:
            continue
        out[str(k)] = v if isinstance(v, (str, int, float, bool)) else str(v)
    if namespace is not None:
        out[_NS_KEY] = str(namespace)
    if ttl_s is not None:
        out[_EXP_KEY] = time.time() + float(ttl_s)
    return out or None


def _strip_internal(metadata):
    if not metadata:
        return {}
    return {k: v for k, v in metadata.items() if k not in (_NS_KEY, _EXP_KEY)}


def _is_expired(metadata, now=None):
    exp = (metadata or {}).get(_EXP_KEY)
    if exp is None:
        return False
    return (now if now is not None else time.time()) >= float(exp)


def _merge_where(where, namespace):
    if namespace is None:
        return where
    ns_filter = {_NS_KEY: str(namespace)}
    if not where:
        return ns_filter
    return {"$and": [where, ns_filter]}


class ChromaMemory(Memory):
    """`path`: a folder to keep the memory in (None: in memory only, gone with the process).
    `collection`: the collection's name (3-512 characters: letters, digits, `.`, `_`, `-`), so one
    folder can hold the memories of several agents. `embedding_function`: any Chroma embedding
    function (default: Chroma's own model). Thread-safe.

    Supports `add` (with optional `id` for upsert, `namespace`, `ttl_s`), `get`, `update`,
    `delete`, `search` (with `where` metadata filter, `min_score`, and `namespace`), and `clear`.
    """

    def __init__(self, path=None, collection="visionloop", embedding_function=None):
        try:
            import chromadb  # noqa: F401
        except ImportError as e:
            raise ImportError("ChromaMemory needs chromadb: pip install chromadb") from e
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
                    self._client = (
                        chromadb.PersistentClient(path=self.path) if self.path else chromadb.EphemeralClient()
                    )
                    self._collection = self._get_collection()
        return self._collection

    def _get_collection(self):
        return self._client.get_or_create_collection(
            self.name,
            metadata={"hnsw:space": "cosine"},  # score = 1 - cosine distance
            embedding_function=self.embedding_function,
        )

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

    def add(self, text, metadata=None, *, id=None, namespace=None, ttl_s=None):
        item_id = id or uuid.uuid4().hex
        meta = _clean(metadata, namespace=namespace, ttl_s=ttl_s)
        with self._lock:
            col = self._open()
            if id is not None:
                col.upsert(ids=[item_id], documents=[text], metadatas=[meta])
            else:
                col.add(ids=[item_id], documents=[text], metadatas=[meta])
        return item_id

    def get(self, id, *, namespace=None):
        with self._lock:
            r = self._open().get(ids=[id], include=["documents", "metadatas"])
        if not r["ids"]:
            return None
        meta = r["metadatas"][0] or {}
        if namespace is not None and meta.get(_NS_KEY) != str(namespace):
            return None
        if _is_expired(meta):
            self.delete(id)
            return None
        return MemoryItem(r["documents"][0], _strip_internal(meta), 1.0, r["ids"][0])

    def update(self, id, text=None, metadata=None, *, namespace=None, ttl_s=None):
        with self._lock:
            existing = self.get(id, namespace=namespace)
            if existing is None:
                return False
            new_text = existing.text if text is None else text
            merged_meta = dict(existing.metadata)
            if metadata is not None:
                merged_meta.update(metadata)
            meta = _clean(merged_meta, namespace=namespace, ttl_s=ttl_s)
            self._open().update(ids=[id], documents=[new_text], metadatas=[meta])
            return True

    def delete(self, id, *, namespace=None):
        with self._lock:
            if namespace is not None:
                existing = self.get(id, namespace=namespace)
                if existing is None:
                    return False
            else:
                r = self._open().get(ids=[id], include=[])
                if not r["ids"]:
                    return False
            self._open().delete(ids=[id])
            return True

    def search(self, query, k=5, *, where=None, min_score=None, namespace=None):
        if not query or k <= 0:
            return []
        merged_where = _merge_where(where, namespace)
        with self._lock:
            collection = self._open()
            n = min(k, collection.count())
            if n <= 0:
                return []
            kwargs = {"query_texts": [query], "n_results": n}
            if merged_where:
                kwargs["where"] = merged_where
            r = collection.query(**kwargs)
        now = time.time()
        out = []
        expired_ids = []
        for item_id, text, metadata, distance in zip(
            r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0], strict=False
        ):
            if _is_expired(metadata, now):
                expired_ids.append(item_id)
                continue
            score = round(1.0 - distance, 4)
            if min_score is not None and score < min_score:
                continue
            out.append(MemoryItem(text, _strip_internal(metadata), score, item_id))
        if expired_ids:
            with self._lock:
                self._open().delete(ids=expired_ids)
        return out

    def clear(self, *, namespace=None):
        with self._lock:
            self._open()
            if namespace is not None:
                self._collection.delete(where={_NS_KEY: str(namespace)})
            else:
                self._client.delete_collection(self.name)
                self._collection = self._get_collection()
