"""One cache node's data: exact entries plus a vector index per namespace.

* exact:   namespace -> exact_key -> entry  (a dict lookup)
* vectors: namespace -> vector index        (nearest neighbor by cosine)
* lru:     every entry, least recently used first; evicts past max_entries
* TTL:     checked on read, plus a periodic sweep

Searching only inside one namespace does two jobs at once. It enforces
isolation (another tenant's or another conversation's answers are never even
candidates), and it keeps each search small.

The node is single-threaded on purpose: one event loop, every operation a short
synchronous call, so no locks are needed. To scale you add nodes (the ring
spreads namespaces across them), not threads.

Durability is optional: if `journal` is set (see durable.py), every successful
put is also appended to a write-ahead log so a restarted node gets it back.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

try:
    import faiss

    # One search is a few dozen microseconds. Extra OpenMP threads only spin and
    # steal CPU from neighbors (this node is single-threaded by design).
    faiss.omp_set_num_threads(1)
except ImportError:  # pragma: no cover - NumPy fallback
    faiss = None


@dataclass
class Entry:
    id: int
    namespace: str
    exact_key: str
    query: str
    vector: np.ndarray | None
    response: dict
    expires_at: float
    guard: str = ""  # numbers in the question; must match for a semantic hit


class VectorIndex:
    """Exact cosine search. Vectors are normalized, so inner product == cosine.

    FAISS IndexFlatIP when installed, NumPy otherwise. A flat index is O(n) per
    query, which is fine up to roughly 100k entries per namespace. Past that, an
    approximate index (HNSW/IVF) would trade a little recall for speed.
    """

    def __init__(self, dim: int):
        self.dim = dim
        if faiss is not None:
            self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        else:
            self.ids = np.zeros(0, dtype=np.int64)
            self.mat = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.index.ntotal) if faiss is not None else len(self.ids)

    def add(self, entry_id: int, vec: np.ndarray) -> None:
        v = np.array(vec, dtype=np.float32).reshape(1, -1)
        if faiss is not None:
            self.index.add_with_ids(v, np.array([entry_id], dtype=np.int64))
        else:
            self.ids = np.append(self.ids, entry_id)
            self.mat = np.vstack([self.mat, v])

    def remove(self, entry_id: int) -> None:
        if faiss is not None:
            self.index.remove_ids(np.array([entry_id], dtype=np.int64))
        else:
            keep = self.ids != entry_id
            self.ids, self.mat = self.ids[keep], self.mat[keep]

    def search(self, vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Best-first list of (entry_id, cosine similarity)."""
        n = len(self)
        if n == 0:
            return []
        q = np.array(vec, dtype=np.float32).reshape(1, -1)
        if faiss is not None:
            scores, ids = self.index.search(q, min(k, n))
            return [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]
        sims = self.mat @ q[0]
        top = np.argsort(-sims)[:k]
        return [(int(self.ids[j]), float(sims[j])) for j in top]


class Store:
    def __init__(self, max_entries: int = 200_000, clock=time.time):
        self.max_entries = max_entries
        self.clock = clock
        self.entries: dict[int, Entry] = {}
        self.exact: dict[str, dict[str, int]] = {}
        self.vectors: dict[str, VectorIndex] = {}
        self.lru: OrderedDict[int, None] = OrderedDict()
        self._next_id = 1
        self.journal = None  # durable.Journal when cache_node.durability is enabled
        self.stats = {"lookups": 0, "exact_hits": 0, "semantic_hits": 0, "misses": 0,
                      "puts": 0, "evictions": 0, "expired": 0, "guard_rejects": 0}

    def __len__(self) -> int:
        return len(self.entries)

    def clear(self) -> None:
        self.entries.clear()
        self.exact.clear()
        self.vectors.clear()
        self.lru.clear()

    def put(self, namespace: str, exact_key: str, query: str, vector: np.ndarray | None,
            response: dict, ttl_s: float, guard: str = "", expires_at: float | None = None) -> int:
        """expires_at overrides ttl_s; a WAL replay uses it to restore the original expiry."""
        old = self.exact.get(namespace, {}).get(exact_key)
        if old is not None:  # same question again: replace the old answer
            self._delete(old)
        eid = self._next_id
        self._next_id += 1
        if vector is not None:
            idx = self.vectors.get(namespace)
            if idx is None:
                idx = self.vectors[namespace] = VectorIndex(len(vector))
            if idx.dim == len(vector):
                idx.add(eid, vector)
            else:  # shouldn't happen: the embedder is part of the namespace
                vector = None
        expiry = expires_at if expires_at is not None else self.clock() + ttl_s
        entry = self.entries[eid] = Entry(eid, namespace, exact_key, query, vector, response, expiry, guard)
        self.exact.setdefault(namespace, {})[exact_key] = eid
        self.lru[eid] = None
        self.stats["puts"] += 1
        while len(self.entries) > self.max_entries:
            self._delete(next(iter(self.lru)))
            self.stats["evictions"] += 1
        if self.journal is not None:
            self.journal.log_put(entry)
        return eid

    def lookup(self, namespace: str, exact_key: str | None, vector: np.ndarray | None,
               threshold: float | None, guard: str | None = None, k: int = 4) -> tuple[Entry | None, str | None, float]:
        """Exact match first (cheapest, always right), then nearest neighbor."""
        self.stats["lookups"] += 1
        now = self.clock()
        if exact_key:
            eid = self.exact.get(namespace, {}).get(exact_key)
            if eid is not None:
                e = self.entries[eid]
                if e.expires_at > now:
                    self.lru.move_to_end(eid)
                    self.stats["exact_hits"] += 1
                    return e, "exact", 1.0
                self._delete(eid)
                self.stats["expired"] += 1
        if vector is not None and threshold is not None:
            idx = self.vectors.get(namespace)
            if idx is not None and idx.dim == len(vector):
                for eid, score in idx.search(vector, k):
                    if score < threshold:
                        break  # best-first: nothing further down can pass
                    e = self.entries.get(eid)
                    if e is None:
                        continue
                    if guard is not None and e.guard != guard:
                        self.stats["guard_rejects"] += 1
                        continue  # similar wording, different numbers: not the same question
                    if e.expires_at <= now:
                        self._delete(eid)
                        self.stats["expired"] += 1
                        continue
                    self.lru.move_to_end(eid)
                    self.stats["semantic_hits"] += 1
                    return e, "semantic", score
        self.stats["misses"] += 1
        return None, None, 0.0

    def sweep(self) -> int:
        now = self.clock()
        expired = [eid for eid, e in self.entries.items() if e.expires_at <= now]
        for eid in expired:
            self._delete(eid)
        self.stats["expired"] += len(expired)
        return len(expired)

    def _delete(self, eid: int) -> None:
        e = self.entries.pop(eid, None)
        if e is None:
            return
        self.lru.pop(eid, None)
        ns_exact = self.exact.get(e.namespace)
        if ns_exact is not None and ns_exact.get(e.exact_key) == eid:
            del ns_exact[e.exact_key]
            if not ns_exact:
                del self.exact[e.namespace]
        if e.vector is not None:
            idx = self.vectors.get(e.namespace)
            if idx is not None:
                idx.remove(eid)
                if len(idx) == 0:
                    del self.vectors[e.namespace]
