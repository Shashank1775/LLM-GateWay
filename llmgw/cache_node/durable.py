"""Cache-node durability: journal every put to the C++ write-ahead log.

Without this, a crashed cache node comes back empty and read repair refills it
one hot entry at a time. With it, the node replays its log on startup and comes
back with what it had.

Only puts are logged. Everything else falls out of replaying puts in order:
* replacements: a later put for the same key replaces the earlier one, as live
* evictions: past max_entries the replay evicts the oldest, as live
* expiry: each record carries its absolute expiry; expired ones are skipped
Deletes would only matter for an explicit flush, and /admin/flush checkpoints
an empty state instead.

Record: u32 header_len | JSON header {ns, k, q, g, exp, r} | raw float32 vector.
The vector stays binary (2 KB for 512 dims instead of ~5 KB of JSON text), and
np.frombuffer reads it back without parsing.
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np

from .store import Entry, Store

_U32 = struct.Struct("<I")


def load_walstore():
    try:
        from ..native import walstore
    except ImportError as e:
        raise SystemExit(
            "cache_node.durability.enabled is set, but the C++ WAL extension isn't built "
            f"({e}). Build it with: python scripts/build_native.py walstore"
        ) from None
    return walstore


def encode(e: Entry) -> bytes:
    header = json.dumps({"ns": e.namespace, "k": e.exact_key, "q": e.query, "g": e.guard,
                         "exp": e.expires_at, "r": e.response}, separators=(",", ":")).encode()
    vec = np.asarray(e.vector, dtype="<f4").tobytes() if e.vector is not None else b""
    return _U32.pack(len(header)) + header + vec


def decode(rec: bytes) -> tuple[dict, np.ndarray | None]:
    (n,) = _U32.unpack_from(rec)
    header = json.loads(rec[4:4 + n])
    # Copy out: a frombuffer view would keep the whole record (JSON included)
    # alive for as long as the entry lives.
    vec = np.frombuffer(rec, dtype="<f4", offset=4 + n).copy() if len(rec) > 4 + n else None
    return header, vec


class Journal:
    def __init__(self, directory: str | Path, sync: str = "interval", sync_interval_ms: int = 10,
                 checkpoint_mb: float = 64):
        walstore = load_walstore()
        self.dir = Path(directory)
        self.wal = walstore.Wal(str(self.dir), sync=sync, sync_interval_ms=int(sync_interval_ms))
        self.checkpoint_bytes = int(checkpoint_mb * 1024 * 1024)
        self.store: Store | None = None
        self.log_bytes = 0  # tracked here so a put doesn't need a stats() round trip
        self.checkpoints = 0
        self.last_checkpoint: dict = {}
        self.recovery: dict = {}

    def recover(self, store: Store) -> dict:
        """Rebuild `store` from disk. Call once, before serving."""
        t0 = time.perf_counter()
        records = self.wal.recover()
        t_native = time.perf_counter()
        now = store.clock()
        recovered = skipped = 0
        store.journal = None  # replaying must not write the same records again
        puts_before = store.stats["puts"]
        try:
            for rec in records:
                h, vec = decode(rec)
                if h["exp"] <= now:
                    skipped += 1
                    continue
                store.put(h["ns"], h["k"], h["q"], vec, h["r"], 0.0, h["g"], expires_at=h["exp"])
                recovered += 1
        finally:
            store.stats["puts"] = puts_before  # /stats "puts" keeps meaning live traffic
            store.journal = self
            self.store = store
        self.log_bytes = self.wal.stats()["log_bytes"]
        self.recovery = {
            "recovered": recovered,
            "skipped_expired": skipped,
            "entries": len(store),  # can be < recovered: replacements and evictions replay too
            "recovery_ms": round((time.perf_counter() - t0) * 1000, 2),
            "wal_recover_ms": round((t_native - t0) * 1000, 2),
            "rebuild_ms": round((time.perf_counter() - t_native) * 1000, 2),
        }
        return self.recovery

    def log_put(self, e: Entry) -> None:
        rec = encode(e)
        self.wal.append(rec)
        self.log_bytes += 8 + len(rec)
        if self.log_bytes >= self.checkpoint_bytes:
            self.checkpoint()

    def checkpoint(self) -> None:
        """Snapshot the live entries and start a new log, so the log (and recovery
        time) stays bounded instead of growing with every replaced or expired entry.

        Runs synchronously on the node's event loop: the snapshot has to match
        the store exactly, and the node is single-threaded by design. The pause
        is measured in last_checkpoint (see results for typical sizes).
        """
        assert self.store is not None, "recover() first"
        t0 = time.perf_counter()
        now = self.store.clock()
        # Least recently used first: replaying the snapshot then rebuilds the
        # LRU order as of this checkpoint (hits since then aren't recorded).
        live = [self.store.entries[eid] for eid in self.store.lru]
        records = [encode(e) for e in live if e.expires_at > now]
        t_encode = time.perf_counter()
        self.wal.checkpoint(records)
        self.log_bytes = self.wal.stats()["log_bytes"]
        self.checkpoints += 1
        self.last_checkpoint = {"entries": len(records), "encode_ms": round((t_encode - t0) * 1000, 2),
                                "write_ms": round((time.perf_counter() - t_encode) * 1000, 2),
                                "total_ms": round((time.perf_counter() - t0) * 1000, 2)}

    def stats(self) -> dict:
        return {"enabled": True, **self.wal.stats(), "checkpoints": self.checkpoints,
                "last_checkpoint": self.last_checkpoint, "recovery": self.recovery}

    def close(self) -> None:
        """Clean shutdown: checkpoint, so the next start replays a compact snapshot."""
        try:
            if self.store is not None:
                self.checkpoint()
        finally:
            self.wal.close()
