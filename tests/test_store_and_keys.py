import numpy as np

from llmgw.cache_node.store import Store
from llmgw.gateway.embeddings import HashingEmbedder
from llmgw.gateway.keys import cache_keys, normalize_text, number_guard

EMB = HashingEmbedder(512)


def body(q, system="be helpful", **kw):
    return {"model": "m", "messages": [{"role": "system", "content": system}, {"role": "user", "content": q}], **kw}


def keys(q, tenant="t1", **kw):
    return cache_keys(tenant, body(q, **kw), max_temperature=1.0, salt="test")


# ---- keys -------------------------------------------------------------------
def test_normalization_ignores_case_and_spacing():
    assert normalize_text("  How do I   REVERSE a List? ") == "how do i reverse a list?"
    assert keys("How do I reverse a list?").exact_key == keys("how do i  reverse a LIST?").exact_key


def test_namespace_isolates_tenants_models_prompts_and_params():
    base = keys("q")
    assert keys("q", tenant="t2").namespace != base.namespace
    assert keys("q", system="be terse").namespace != base.namespace
    assert keys("q", max_tokens=10).namespace != base.namespace
    assert cache_keys("t1", {**body("q"), "model": "other"}, max_temperature=1, salt="test").namespace != base.namespace
    assert cache_keys("t1", body("q"), max_temperature=1, salt="v2").namespace != base.namespace


def test_uncacheable_requests():
    assert keys("q", temperature=1.5) is None  # explicitly asking for randomness
    assert keys("q", tools=[{"type": "function"}]) is None
    assert keys("q", n=3) is None
    assert cache_keys("t", {"messages": [{"role": "assistant", "content": "x"}]}, max_temperature=1, salt="") is None


def test_number_guard():
    assert number_guard("convert 5 km to miles") == "5"
    assert number_guard("convert 50 km to miles") == "50"
    assert number_guard("no numbers") == ""


# ---- store ------------------------------------------------------------------
def put(store, ns, q, ttl=60):
    k = keys(q)
    store.put(ns, k.exact_key, k.query_text, EMB.embed(k.query_text), {"answer": q}, ttl, k.guard)
    return k


def look(store, ns, q, threshold=0.85):
    k = keys(q)
    return store.lookup(ns, k.exact_key, EMB.embed(k.query_text), threshold, k.guard)


def test_exact_then_semantic_hits():
    s = Store()
    put(s, "ns", "How do I reverse a list in Python?")
    e, kind, sim = look(s, "ns", "how do i reverse a list in python?")
    assert kind == "exact" and sim == 1.0
    e, kind, sim = look(s, "ns", "How do I reverse a list in Python")  # no question mark
    assert kind == "semantic" and sim > 0.85 and e.response["answer"].startswith("How do I reverse")


def test_threshold_rejects_different_questions():
    s = Store()
    put(s, "ns", "How do I reverse a list in Python?")
    e, kind, _ = look(s, "ns", "What is the capital of France?")
    assert e is None and kind is None


def test_numbers_must_match_for_semantic_hits():
    s = Store()
    put(s, "ns", "convert 5 km to miles")
    e, _, _ = look(s, "ns", "convert 50 km to miles", threshold=0.5)
    assert e is None
    assert s.stats["guard_rejects"] == 1


def test_namespaces_never_share_answers():
    s = Store()
    put(s, "tenant-a", "How do I reverse a list in Python?")
    e, _, _ = look(s, "tenant-b", "How do I reverse a list in Python?")
    assert e is None


def test_ttl_expiry():
    now = [1000.0]
    s = Store(clock=lambda: now[0])
    put(s, "ns", "q one", ttl=10)
    assert look(s, "ns", "q one")[0] is not None
    now[0] += 11
    assert look(s, "ns", "q one")[0] is None
    assert len(s) == 0


def test_lru_eviction_keeps_recently_used():
    s = Store(max_entries=2)
    put(s, "ns", "alpha question")
    put(s, "ns", "beta question")
    look(s, "ns", "alpha question")  # touch alpha
    put(s, "ns", "gamma question")  # evicts beta, the least recently used
    assert look(s, "ns", "alpha question", threshold=0.99)[0] is not None
    assert look(s, "ns", "beta question", threshold=0.99)[0] is None
    assert s.stats["evictions"] == 1


def test_overwrite_same_question_keeps_one_entry():
    s = Store()
    put(s, "ns", "same question")
    put(s, "ns", "same question")
    assert len(s) == 1
    assert len(s.vectors["ns"]) == 1


def test_embedding_is_deterministic_and_normalized():
    v1, v2 = EMB.embed("hello world"), EMB.embed("hello world")
    assert np.allclose(v1, v2) and abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5
