"""Cache-node durability: a Store journaled to the WAL comes back after a restart."""
import pytest

pytest.importorskip("llmgw.native.walstore", reason="build it: python scripts/build_native.py walstore")

from fastapi.testclient import TestClient  # noqa: E402

from llmgw import config as C  # noqa: E402
from llmgw.cache_node.app import create_app  # noqa: E402
from llmgw.cache_node.durable import Journal, decode, encode  # noqa: E402
from llmgw.cache_node.store import Store  # noqa: E402
from llmgw.common import vectors  # noqa: E402
from llmgw.gateway.embeddings import HashingEmbedder  # noqa: E402
from llmgw.gateway.keys import cache_keys  # noqa: E402

EMB = HashingEmbedder(512)


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def keys(q):
    return cache_keys("t1", {"model": "m", "messages": [{"role": "user", "content": q}]},
                      max_temperature=1.0, salt="test")


def put(store, q, ttl=3600.0):
    k = keys(q)
    store.put(k.namespace, k.exact_key, k.query_text, EMB.embed(k.query_text), {"answer": q}, ttl, k.guard)


def lookup(store, q, threshold=0.8):
    k = keys(q)
    return store.lookup(k.namespace, k.exact_key, EMB.embed(k.query_text), threshold, k.guard)


def journaled(d, clock, **kw):
    store = Store(clock=clock)
    j = Journal(d, sync="none", **kw)
    info = j.recover(store)
    return store, j, info


def test_encode_roundtrip():
    store = Store()
    put(store, "How do I reverse a list in Python?")
    e = next(iter(store.entries.values()))
    h, vec = decode(encode(e))
    assert (h["ns"], h["k"], h["q"], h["g"], h["exp"], h["r"]) == (e.namespace, e.exact_key, e.query, e.guard,
                                                                    e.expires_at, e.response)
    assert vec.dtype.name == "float32" and (vec == e.vector).all()


def test_restart_recovers_exact_and_semantic_hits_and_skips_expired(tmp_path):
    clock = Clock()
    store, j, info = journaled(tmp_path, clock)
    assert info["recovered"] == 0
    put(store, "How do I reverse a list in Python?")
    put(store, "What is the capital of France?")
    put(store, "a question that expires soon", ttl=10)
    put(store, "What is the capital of France?")  # a replacement: replays to one entry
    j.wal.close()  # a crash: no clean-shutdown checkpoint, only the log

    clock.t += 60  # the short-TTL entry is past its expiry when the node comes back
    store2, j2, info = journaled(tmp_path, clock)
    assert info["recovered"] == 3 and info["skipped_expired"] == 1 and info["entries"] == 2
    e, kind, _ = lookup(store2, "What is the capital of France?")
    assert kind == "exact" and e.response == {"answer": "What is the capital of France?"}
    e, kind, sim = lookup(store2, "how do i reverse a python list")
    assert kind == "semantic" and e.response["answer"] == "How do I reverse a list in Python?", sim
    assert lookup(store2, "a question that expires soon")[0] is None
    assert e.expires_at == 1_000_000.0 + 3600  # original expiry restored, not reset by the replay
    assert store2.stats["puts"] == 0  # replay doesn't count as live traffic
    j2.close()


def test_checkpoint_when_log_is_big_and_clean_shutdown(tmp_path):
    clock = Clock()
    store, j, _ = journaled(tmp_path, clock, checkpoint_mb=0.05)  # ~50 KB: a checkpoint every ~20 puts
    for i in range(100):
        put(store, f"question number {i} about consensus")
    assert j.checkpoints >= 2
    gen = j.wal.stats()["generation"]
    j.close()  # clean shutdown checkpoints once more
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"snapshot-{gen + 1}.bin", f"wal-{gen + 1}.log"]

    store2, j2, info = journaled(tmp_path, clock)
    assert info["entries"] == 100 and info["recovered"] == 100
    for i in (0, 57, 99):
        assert lookup(store2, f"question number {i} about consensus")[1] == "exact"
    j2.close()


def test_lru_bound_holds_after_replay(tmp_path):
    clock = Clock()
    store = Store(max_entries=10, clock=clock)
    j = Journal(tmp_path, sync="none")
    j.recover(store)
    for i in range(25):
        put(store, f"q{i} distinct words {i}")
    j.wal.close()
    store2 = Store(max_entries=10, clock=clock)
    j2 = Journal(tmp_path, sync="none")
    info = j2.recover(store2)
    assert info["entries"] == 10  # evictions happen again during replay
    assert lookup(store2, "q24 distinct words 24")[1] == "exact"
    assert lookup(store2, "q0 distinct words 0")[0] is None
    j2.close()


def test_cache_node_app_restarts_warm(tmp_path):
    cfg = C.deep_merge(C.DEFAULTS, {"cache_node": {"durability": {"enabled": True, "dir": str(tmp_path),
                                                                   "sync": "interval"}}})
    k = keys("What is a write-ahead log?")
    vec = EMB.embed(k.query_text)
    with TestClient(create_app(cfg, "cache-x")) as client:
        r = client.post("/put", json={"namespace": k.namespace, "exact_key": k.exact_key, "query": k.query_text,
                                      "vector": vectors.encode(vec), "response": {"answer": 42}, "ttl_s": 3600})
        assert r.json() == {"ok": True}
        assert client.get("/stats").json()["durability"]["appends"] == 1
    # Leaving the block ran the lifespan shutdown: checkpoint + close.
    assert (tmp_path / "cache-x" / "snapshot-1.bin").exists()

    with TestClient(create_app(cfg, "cache-x")) as client:
        stats = client.get("/stats").json()
        assert stats["entries"] == 1 and stats["durability"]["recovery"]["recovered"] == 1
        hit = client.post("/lookup", json={"namespace": k.namespace, "exact_key": k.exact_key}).json()
        assert hit["hit"] and hit["response"] == {"answer": 42}
        client.post("/admin/flush")
    with TestClient(create_app(cfg, "cache-x")) as client:
        assert client.get("/stats").json()["entries"] == 0  # a flush stays flushed


def test_missing_extension_message(monkeypatch):
    import builtins

    from llmgw.cache_node import durable

    real = builtins.__import__

    def no_native(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "native" or name.endswith(".native") or (fromlist and "walstore" in fromlist):
            raise ImportError("No module named 'walstore'")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", no_native)
    with pytest.raises(SystemExit, match="build_native.py walstore"):
        durable.load_walstore()
