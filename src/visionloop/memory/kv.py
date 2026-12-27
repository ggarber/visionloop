"""KVStore: a thread-safe, namespaced key-value / procedural store with optional TTL, JSON
persistence, and bounded LLM compaction."""

import json
import os
import tempfile
import threading
import time
from pathlib import Path


class KVStore:
    """Thread-safe key-value store with namespaces, optional TTL, optional JSON file persistence,
    and `compact()` for bounded procedural learnings."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._data = {}  # namespace -> {key: {"value": Any, "updated_at": float, "expires_at": float | None}}
        if self.path is not None and self.path.exists():
            self._load()

    def _load(self):
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = raw
        except (OSError, ValueError):
            self._data = {}

    def _save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".kv-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2)
            os.replace(tmp, self.path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _prune_ns(self, ns, now=None):
        bucket = self._data.get(ns)
        if not bucket:
            return False
        t = time.time() if now is None else now
        expired = [k for k, entry in bucket.items()
                   if entry.get("expires_at") is not None and t >= entry["expires_at"]]
        for k in expired:
            del bucket[k]
        return bool(expired)

    def get(self, key, default=None, *, namespace="default"):
        with self._lock:
            if self._prune_ns(namespace):
                self._save()
            entry = self._data.get(namespace, {}).get(key)
            return entry["value"] if entry is not None else default

    def set(self, key, value, *, namespace="default", ttl_s=None):
        now = time.time()
        expires_at = (now + float(ttl_s)) if ttl_s is not None else None
        with self._lock:
            bucket = self._data.setdefault(namespace, {})
            bucket[str(key)] = {"value": value, "updated_at": now, "expires_at": expires_at}
            self._save()

    def delete(self, key, *, namespace="default"):
        with self._lock:
            bucket = self._data.get(namespace)
            if not bucket or key not in bucket:
                return False
            del bucket[key]
            self._save()
            return True

    def keys(self, *, namespace="default"):
        with self._lock:
            if self._prune_ns(namespace):
                self._save()
            return list(self._data.get(namespace, ()))

    def items(self, *, namespace="default"):
        with self._lock:
            if self._prune_ns(namespace):
                self._save()
            return {k: entry["value"] for k, entry in self._data.get(namespace, {}).items()}

    def clear(self, *, namespace=None):
        with self._lock:
            if namespace is None:
                self._data.clear()
            else:
                self._data.pop(namespace, None)
            self._save()

    def __len__(self):
        with self._lock:
            changed = False
            for ns in list(self._data):
                changed = self._prune_ns(ns) or changed
            if changed:
                self._save()
            return sum(len(b) for b in self._data.values())

    def compact(self, summarize_fn, *, namespace="default", max_items=20):
        """When the namespace holds more than `max_items` live entries, calls
        `summarize_fn(items_dict)` (which returns a compacted dict `{key: value}`) and replaces
        the namespace's entries with the result. Returns True if compacted."""
        with self._lock:
            if self._prune_ns(namespace):
                self._save()
            bucket = self._data.get(namespace, {})
            if len(bucket) <= max_items:
                return False
            snapshot = {k: entry["value"] for k, entry in bucket.items()}
        compacted = summarize_fn(snapshot)
        if not isinstance(compacted, dict):
            raise TypeError("summarize_fn must return a dict, got %s" % type(compacted).__name__)
        now = time.time()
        with self._lock:
            self._data[namespace] = {
                str(k): {"value": v, "updated_at": now, "expires_at": None}
                for k, v in compacted.items()
            }
            self._save()
        return True
