"""End-to-end tests against a real local cluster: separate processes, real
HTTP, real Redis. Nodes are crashed with SIGKILL."""
import asyncio
import json
import time

import httpx

from llmgw.gateway.keys import cache_keys
from llmgw.gateway.ring import HashRing


def gw(cluster, i=0):
    return cluster.cfg["gateways"][i]["url"]


def ask(url, q, key="sk-t1", system="be helpful", **kw):
    headers = {"authorization": f"Bearer {key}", **kw.pop("headers", {})}
    body = {"model": "m", "messages": [{"role": "system", "content": system}, {"role": "user", "content": q}],
            "temperature": 0, **kw}
    return httpx.post(f"{url}/v1/chat/completions", json=body, headers=headers, timeout=30)


def backend_calls(cluster):
    return sum(httpx.get(f"{b['url']}/stats").json()["calls"] for b in cluster.cfg["backends"])


def content(r):
    return r.json()["choices"][0]["message"]["content"]


def test_miss_then_hit_from_another_gateway(cluster):
    r1 = ask(gw(cluster, 0), "What is a hash ring?")
    assert r1.status_code == 200 and r1.headers["x-cache"] == "miss"
    time.sleep(0.2)  # cache writes happen in the background
    r2 = ask(gw(cluster, 1), "what is a   HASH ring?")
    assert r2.headers["x-cache"] == "hit-exact"
    assert content(r2) == content(r1)


def test_semantic_hit_and_tenant_isolation(cluster):
    ask(gw(cluster), "How do I sort a dictionary by value in Python?", key="sk-t2")
    time.sleep(0.2)
    r = ask(gw(cluster, 1), "How do I sort a dictionary by value in Python", key="sk-t2")
    assert r.headers["x-cache"] == "hit-semantic" and float(r.headers["x-cache-similarity"]) >= 0.85
    other_tenant = ask(gw(cluster), "How do I sort a dictionary by value in Python?", key="sk-t3")
    assert other_tenant.headers["x-cache"] == "miss"


def test_numbers_must_match(cluster):
    ask(gw(cluster), "convert 5 km to miles", key="sk-t2")
    time.sleep(0.2)
    r = ask(gw(cluster), "convert 50 km to miles", key="sk-t2")
    assert r.headers["x-cache"] == "miss" and "50 km" in content(r)


def test_streaming_miss_then_streaming_hit(cluster):
    def stream(q):
        body = {"model": "m", "messages": [{"role": "user", "content": q}], "temperature": 0, "stream": True}
        parts = []
        with httpx.stream("POST", f"{gw(cluster)}/v1/chat/completions", json=body,
                          headers={"authorization": "Bearer sk-t4"}, timeout=30) as r:
            for line in r.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
                    if delta:
                        parts.append(delta)
            return r.headers["x-cache"], "".join(parts)

    kind1, text1 = stream("Stream me an answer about replication")
    time.sleep(0.2)
    kind2, text2 = stream("Stream me an answer about replication")
    assert (kind1, kind2) == ("miss", "hit-exact")
    assert text1 == text2 and text1.startswith("Answer to: Stream me an answer")


def test_coalescing_collapses_concurrent_duplicates(cluster):
    before = backend_calls(cluster)

    async def burst():
        async with httpx.AsyncClient(timeout=30) as c:
            body = {"model": "m", "messages": [{"role": "user", "content": "the same brand-new question"}], "temperature": 0}
            reqs = [c.post(f"{gw(cluster, i % 2)}/v1/chat/completions", json=body,
                           headers={"authorization": "Bearer sk-t5"}) for i in range(40)]
            return await asyncio.gather(*reqs)

    responses = asyncio.run(burst())
    assert all(r.status_code == 200 for r in responses)
    assert backend_calls(cluster) - before == 1
    kinds = [r.headers["x-cache"] for r in responses]
    assert kinds.count("miss") == 1 and kinds.count("coalesced") + kinds.count("hit-exact") == 39


def test_cache_node_crash_then_read_repair(cluster):
    q, system = "Which node holds this answer?", "repair test"
    keys = cache_keys("t6", {"model": "m", "temperature": 0, "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": q}]},
        max_temperature=1.0, salt="v1|hashing|512")
    ring = HashRing([n["id"] for n in cluster.cfg["cache_nodes"]], 128)
    primary, replica = ring.lookup(keys.namespace, 2)

    first = ask(gw(cluster), q, key="sk-t6", system=system)
    time.sleep(0.2)
    assert ask(gw(cluster), q, key="sk-t6", system=system).headers["x-cache-node"] == primary

    cluster.kill(primary)  # crash: its memory is gone
    r = ask(gw(cluster), q, key="sk-t6", system=system)
    assert r.status_code == 200 and r.headers["x-cache"] == "hit-exact"
    assert r.headers["x-cache-node"] == replica and content(r) == content(first)

    cluster.start(primary)  # comes back empty
    time.sleep(1.5)  # rise_after=2 health checks at 0.3s
    r = ask(gw(cluster), q, key="sk-t6", system=system)
    assert r.headers["x-cache-node"] == replica  # primary missed; the replica answered
    time.sleep(0.3)  # read repair runs in the background
    r = ask(gw(cluster), q, key="sk-t6", system=system)
    assert r.headers["x-cache-node"] == primary  # repaired


def test_backend_failover_and_circuit_breaker(cluster):
    primary = cluster.cfg["backends"][0]["url"]
    httpx.post(f"{primary}/admin/config", json={"failure_rate": 1.0})
    try:
        used = [ask(gw(cluster), f"failover question {i}", key="sk-t7").headers["x-backend"] for i in range(6)]
        assert used == ["fallback"] * 6
        assert httpx.get(f"{gw(cluster)}/stats").json()["backends"]["primary"] == "open"
    finally:
        httpx.post(f"{primary}/admin/config", json={"failure_rate": 0.0})
    time.sleep(1.1)  # cooldown, then one trial request closes the circuit
    assert ask(gw(cluster), "after recovery", key="sk-t7").headers["x-backend"] == "primary"


def test_redis_outage_keeps_serving(cluster):
    cluster.kill("redis")
    try:
        rs = [ask(gw(cluster, i % 2), f"no redis {i}", key="sk-t8") for i in range(6)]
        assert all(r.status_code == 200 for r in rs)
        assert httpx.get(f"{gw(cluster)}/stats").json()["redis"] == "unavailable"
    finally:
        cluster.start("redis")


def test_rate_limit_returns_429(cluster):
    async def flood(n):
        async with httpx.AsyncClient(timeout=30) as c:
            reqs = [c.post(f"{gw(cluster, i % 2)}/v1/chat/completions",
                           json={"model": "m", "messages": [{"role": "user", "content": "cheap cached question"}],
                                 "temperature": 0},
                           headers={"authorization": "Bearer sk-t9"}) for i in range(n)]
            return await asyncio.gather(*reqs)

    # After the Redis-outage test, each gateway's Redis circuit needs one
    # successful trial call to close again; until then limits are local.
    time.sleep(1.2)
    for i in range(2):
        ask(gw(cluster, i), "warm-up", key="sk-t1")
    t0 = time.time()
    responses = asyncio.run(flood(150))
    elapsed = time.time() - t0
    codes = [r.status_code for r in responses]
    assert codes.count(429) > 0
    # limit is 20/s with a burst of 50, shared by both gateways
    fallback = sum(float(line.split()[-1]) for i in range(2)
                   for line in httpx.get(f"{gw(cluster, i)}/metrics").text.splitlines()
                   if line.startswith("llmgw_ratelimit_fallback_total"))
    assert codes.count(200) <= 50 + 20 * elapsed + 2, (codes.count(200), elapsed, fallback)
    limited = next(r for r in responses if r.status_code == 429)
    assert int(limited.headers["retry-after"]) >= 1


def test_no_cache_header_skips_the_cache(cluster):
    ask(gw(cluster), "bypass me", key="sk-t1")
    time.sleep(0.2)
    r = ask(gw(cluster), "bypass me", key="sk-t1", headers={"cache-control": "no-cache"})
    assert r.headers["x-cache"] == "bypass"


def test_follower_takes_over_when_leader_dies(cluster):
    """A leader that crashed stops renewing its lease; a waiting request must
    notice the lease lapse and call the model itself, not wait forever."""
    import redis as redis_sync

    q = "orphaned lease question"
    keys = cache_keys("t2", {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": q}]},
                      max_temperature=1.0, salt="v1|hashing|512")
    r = redis_sync.Redis.from_url(cluster.cfg["redis"]["url"])
    r.set(f"lease:{keys.exact_key}", "dead-gateway:token", px=1500)  # a leader that will never finish
    t0 = time.time()
    body = {"model": "m", "messages": [{"role": "user", "content": q}], "temperature": 0}
    resp = httpx.post(f"{gw(cluster)}/v1/chat/completions", json=body,
                      headers={"authorization": "Bearer sk-t2"}, timeout=30)
    waited = time.time() - t0
    assert resp.status_code == 200 and resp.headers["x-cache"] == "miss"
    assert 1.2 < waited < 4.0  # waited for the lease to lapse, then took over
