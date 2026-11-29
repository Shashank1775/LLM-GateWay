"""Run the experiments and write results/results.md.

    python -m bench.experiments                 # everything (~8 minutes)
    python -m bench.experiments cache failures  # just some
    python -m bench.experiments edge            # the Go edge proxy (needs bin/edge; built if missing)
    python -m bench.experiments wal             # C++ WAL: append and recovery speed (no cluster needed)
    python -m bench.experiments wal_drill       # cache-node crash with and without the WAL (bench/timeline.py)
    python -m bench.experiments report          # rebuild results.md from saved JSON

Each experiment starts a fresh local cluster with its own settings, drives
load with bench.loadgen, and reads numbers from three places: the clients,
the mock backends' call counters, and the gateways' metrics and logs.
"""
from __future__ import annotations

import asyncio
import json
import random
import shutil
import sys
import time
from pathlib import Path

import httpx
import redis
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llmgw.common.hashing import h64  # noqa: E402
from llmgw.config import deep_merge  # noqa: E402
from llmgw.gateway.ring import HashRing  # noqa: E402
from scripts.cluster import Cluster  # noqa: E402

from . import loadgen  # noqa: E402
from .workload import make_workload  # noqa: E402

RESULTS = ROOT / "results"

BENCH = {
    "embeddings": {"provider": "hashing", "dim": 512},
    "gateway": {
        "cache": {"similarity_threshold": 0.96},  # from the threshold sweep for this embedder
        "rate_limit": {"mode": "redis", "requests_per_s": 100000, "burst": 100000},
        "membership": {"health_interval_s": 0.5, "fail_after": 2, "rise_after": 2},
        "backends": {"breaker": {"failure_threshold": 5, "cooldown_s": 3.0}},
    },
    "mock_backend": {"base_latency_ms": 400, "per_token_ms": 8, "jitter_ms": 100, "answer_tokens": 24,
                     "max_concurrency": 64},
    # Off for every experiment except exp_edge, so the earlier experiments run
    # exactly as they did when their results were published.
    "edge": {"enabled": False},
}


class cluster_with:
    def __init__(self, name: str, overrides: dict | None = None, gateways: int | None = None):
        self.name, self.overrides, self.gateways = name, overrides or {}, gateways

    def __enter__(self) -> Cluster:
        base = yaml.safe_load((ROOT / "config.yaml").read_text())
        cfg = deep_merge(deep_merge(base, BENCH), self.overrides)
        workdir = ROOT / ".cluster" / "bench" / self.name
        shutil.rmtree(workdir, ignore_errors=True)
        workdir.mkdir(parents=True)
        cfg["gateway"]["log_dir"] = str(workdir / "gw")
        # Each experiment gets its own (fresh) WAL directory when durability is on.
        cfg.setdefault("cache_node", {}).setdefault("durability", {})["dir"] = str(workdir / "data")
        path = workdir / "config.yaml"
        path.write_text(yaml.safe_dump(cfg))
        self.c = Cluster(str(path), workdir=workdir)
        self.c.up(self.gateways)
        self.c.gw_log_dir = workdir / "gw"
        return self.c

    def __exit__(self, *exc) -> None:
        self.c.down()


# ---- helpers -------------------------------------------------------------------
def backend_calls(c: Cluster) -> dict:
    return {b["id"]: httpx.get(f"{b['url']}/stats").json()["calls"] for b in c.cfg["backends"]}


def gateway_counter(c: Cluster, metric: str) -> float:
    total = 0.0
    for g in c.cfg["gateways"]:
        try:
            text = httpx.get(f"{g['url']}/metrics", timeout=2).text
        except httpx.HTTPError:
            continue
        total += sum(float(line.split()[-1]) for line in text.splitlines() if line.startswith(metric))
    return total


def gateway_logs(c: Cluster) -> list[dict]:
    out = []
    for f in Path(c.gw_log_dir).glob("*.jsonl"):
        out += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return out


def edge_counter(c: Cluster, metric: str) -> float:
    text = httpx.get(f"{c.edge_url()}/edge/metrics", timeout=2).text
    return sum(float(line.split()[-1]) for line in text.splitlines()
               if line.startswith(metric) and line[len(metric)] in " {")


def redis_commands(c: Cluster) -> dict[str, int]:
    """Calls per Redis command so far (INFO commandstats), minus INFO itself."""
    from urllib.parse import urlparse
    port = urlparse(c.cfg["redis"]["url"]).port
    stats = redis.Redis(port=port).info("commandstats")
    return {k.removeprefix("cmdstat_"): v["calls"] for k, v in stats.items() if k != "cmdstat_info"}


def diff_counts(before: dict, after: dict) -> dict:
    out = {k: after[k] - before.get(k, 0) for k in after}
    return {k: v for k, v in sorted(out.items()) if v}


def set_backend(c: Cluster, backend: str, failure_rate: float) -> None:
    url = next(b["url"] for b in c.cfg["backends"] if b["id"] == backend)
    httpx.post(f"{url}/admin/config", json={"failure_rate": failure_rate})


def phase_stats(records: list[dict], start: float, end: float) -> dict:
    rs = [r for r in records if start <= r["t"] < end]
    ok = [r for r in rs if r.get("status") == 200]
    lat = [r["latency_ms"] for r in ok]
    served = [r for r in ok if (r.get("cache") or "").startswith("hit") or r.get("cache") == "coalesced"]
    return {
        "requests": len(rs),
        "errors": len(rs) - len(ok),
        "p50_ms": round(loadgen.pct(lat, 50), 1),
        "p99_ms": round(loadgen.pct(lat, 99), 1),
        "served_from_cache": round(len(served) / max(1, len(ok)), 3),
        "by_fallback_model": sum(r.get("backend") == "fallback" for r in ok),
        "lb_retries": sum(r.get("lb_retries", 0) for r in rs),
    }


def save(name: str, data: dict) -> dict:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=2))
    return data


# ---- experiments -----------------------------------------------------------------
def exp_ring() -> dict:
    """How evenly namespaces spread, and how many move when a node joins."""
    rng = random.Random(0)
    keys = [f"ns-{rng.getrandbits(64):x}" for _ in range(100_000)]
    nodes = ["cache-a", "cache-b", "cache-c"]
    balance = []
    for v in (1, 8, 32, 128, 256):
        ring = HashRing(nodes, v)
        counts = {n: 0 for n in nodes}
        for k in keys:
            counts[ring.lookup(k)[0]] += 1
        mean = len(keys) / len(nodes)
        balance.append({"virtual_nodes": v, "max_over_mean": round(max(counts.values()) / mean, 3),
                        "min_over_mean": round(min(counts.values()) / mean, 3)})
    before, after = HashRing(nodes, 128), HashRing(nodes + ["cache-d"], 128)
    moved_ring = sum(before.lookup(k)[0] != after.lookup(k)[0] for k in keys) / len(keys)
    moved_mod = sum(h64(k) % 3 != h64(k) % 4 for k in keys) / len(keys)
    return save("ring", {"balance": balance, "moved_when_adding_4th_node": {
        "consistent_hashing": round(moved_ring, 3), "hash_mod_n": round(moved_mod, 3), "ideal": 0.25}})


def exp_cache() -> dict:
    """Same 3,000-request workload with no cache, exact-only, and exact + semantic."""
    work = make_workload(3000, seed=7)
    out = {}
    for label, overrides in [("no cache", {"gateway": {"cache": {"enabled": False}}}),
                             ("exact only", {"gateway": {"cache": {"semantic": False}}}),
                             ("exact + semantic", {})]:
        with cluster_with("cache-" + label.replace(" ", "-").replace("+", "plus"), overrides) as c:
            t0 = time.monotonic()
            recs = asyncio.run(loadgen.run(c.gateway_urls(), work, concurrency=48))
            s = loadgen.summarize(recs, time.monotonic() - t0)
            s["backend_calls"] = sum(backend_calls(c).values())
            out[label] = s
        print(f"  cache/{label}: {s['backend_calls']} model calls, p50 {s['p50_ms']:.0f} ms, "
              f"served without model {s['served_without_model']:.1%}, wrong {s['wrong_answers']}")
    return save("cache", out)


def exp_coalescing() -> dict:
    """200 requests at once: 10 brand-new questions x 20 copies each (a "thundering herd")."""
    items = [{"q": f"Brand-new question {i // 20} about consensus protocols", "intent": None} for i in range(200)]
    random.Random(3).shuffle(items)
    out = {}
    for label, enabled in [("off", False), ("on", True)]:
        with cluster_with(f"coalesce-{label}", {"gateway": {"coalescing": {"enabled": enabled}}}) as c:
            t0 = time.monotonic()
            recs = asyncio.run(loadgen.run(c.gateway_urls(), items, concurrency=200))
            s = loadgen.summarize(recs, time.monotonic() - t0)
            out[label] = {"requests": 200, "distinct_questions": 10, "model_calls": sum(backend_calls(c).values()),
                          "p50_ms": round(s["p50_ms"], 1), "p99_ms": round(s["p99_ms"], 1),
                          "outcomes": s["outcomes"], "errors": s["errors"]}
        print(f"  coalescing {label}: {out[label]['model_calls']} model calls, p99 {out[label]['p99_ms']:.0f} ms")
    return save("coalescing", out)


def exp_failures() -> dict:
    """Steady 30 req/s for 45 s; break something at 15 s, fix it at 30 s."""
    scenarios = {
        "cache node crash (cache-b)": (lambda c: c.kill("cache-b"), lambda c: c.start("cache-b")),
        "gateway crash (gw-2)": (lambda c: c.kill("gw-2"), lambda c: c.start("gw-2")),
        "primary model down": (lambda c: set_backend(c, "primary", 1.0), lambda c: set_backend(c, "primary", 0.0)),
        "redis crash": (lambda c: c.kill("redis"), lambda c: c.start("redis")),
    }
    work = make_workload(1350, seed=11)  # 30 req/s x 45 s
    out = {}
    for name, (fail, recover) in scenarios.items():
        slug = "fail-" + name.split(" (")[0].replace(" ", "-")
        with cluster_with(slug) as c:
            events = [(15.0, lambda c=c, f=fail: f(c)), (30.0, lambda c=c, r=recover: r(c))]
            recs = asyncio.run(loadgen.run(c.gateway_urls(), work, rate=30, events=events))
            res = {
                "before (5-15 s)": phase_stats(recs, 5, 15),
                "during (15-30 s)": phase_stats(recs, 15, 30),
                "after (30-45 s)": phase_stats(recs, 30, 60),
                "total_errors": sum(r.get("status") != 200 for r in recs),
                "read_repairs": gateway_counter(c, "llmgw_read_repairs_total"),
                "ratelimit_fallback_decisions": gateway_counter(c, "llmgw_ratelimit_fallback_total"),
            }
            out[name] = res
        print(f"  {name}: errors={res['total_errors']} during p99={res['during (15-30 s)']['p99_ms']} ms")
    return save("failures", out)


def exp_ratelimit() -> dict:
    """Limit 50 req/s (burst 50) per key; offer 200 req/s for 10 s across 3 gateways."""
    items = [{"q": "a cheap cached question", "intent": None}] * 2000
    out = {}
    for label, rl in [("redis token bucket", {"mode": "redis"}),
                      ("local_sync, 250 ms", {"mode": "local_sync", "sync_interval_s": 0.25}),
                      ("local_sync, 1 s", {"mode": "local_sync", "sync_interval_s": 1.0})]:
        overrides = {"gateway": {"rate_limit": {"requests_per_s": 50, "burst": 50, **rl}},
                     "mock_backend": {"base_latency_ms": 5, "per_token_ms": 0, "jitter_ms": 0}}
        with cluster_with("rl-" + rl["mode"] + str(rl.get("sync_interval_s", "")), overrides) as c:
            recs = asyncio.run(loadgen.run(c.gateway_urls(), items, rate=200))
            duration = max(r["t"] for r in recs)
            admitted = sum(r.get("status") == 200 for r in recs)
            logs = [r for r in gateway_logs(c) if "rl_ms" in r]
            out[label] = {"offered": len(recs), "admitted": admitted, "rejected_429": sum(r.get("status") == 429 for r in recs),
                          "duration_s": round(duration, 2), "admitted_per_s": round(admitted / duration, 1),
                          "target_per_s": 50, "overshoot": round(admitted / (50 * duration + 50) - 1, 3),
                          "limiter_p50_ms": round(loadgen.pct([r["rl_ms"] for r in logs], 50), 3),
                          "limiter_p99_ms": round(loadgen.pct([r["rl_ms"] for r in logs], 99), 3)}
        print(f"  {label}: {out[label]['admitted_per_s']} admitted/s (target 50), limiter p50 {out[label]['limiter_p50_ms']} ms")
    return save("ratelimit", out)


def exp_scaling() -> dict:
    """Throughput of warm-cache traffic with 1, 2 and 3 gateways (closed loop, 64 clients)."""
    distinct = [{"q": f"How do I {t} in Python?", "intent": None} for t in
                ["reverse a list", "sort a list", "read a file", "parse JSON", "merge dicts", "make a thread"]]
    items = distinct * 1000
    out = {}
    for n in (1, 2, 3):
        with cluster_with(f"scale-{n}", gateways=n) as c:
            asyncio.run(loadgen.run(c.gateway_urls(n), distinct, concurrency=6))  # warm
            time.sleep(0.5)
            t0 = time.monotonic()
            recs = asyncio.run(loadgen.run(c.gateway_urls(n), items, concurrency=64))
            s = loadgen.summarize(recs, time.monotonic() - t0)
            out[f"{n} gateway{'s' if n > 1 else ''}"] = {"throughput_rps": round(s["throughput_rps"], 1),
                                                          "p50_ms": round(s["p50_ms"], 1), "p99_ms": round(s["p99_ms"], 1),
                                                          "hit_rate": round(s["hit_rate"], 3)}
        print(f"  {n} gateway(s): {out[list(out)[-1]]['throughput_rps']} req/s")
    import os
    out["machine_cpus"] = os.cpu_count()
    return save("scaling", out)


def exp_edge() -> dict:
    """The Go edge: burst routing (hash vs round robin), a gateway crash, and added latency."""
    out: dict = {}

    # 1. Burst: exp_coalescing's 200 requests, all through the edge.
    items = [{"q": f"Brand-new question {i // 20} about consensus protocols", "intent": None} for i in range(200)]
    random.Random(3).shuffle(items)
    burst = {}
    for policy in ("hash", "round_robin"):
        with cluster_with(f"edge-burst-{policy}", {"edge": {"enabled": True, "policy": policy}}) as c:
            idle0 = redis_commands(c)
            time.sleep(2.0)
            idle = sum(diff_counts(idle0, redis_commands(c)).values())  # background traffic, for scale
            before = redis_commands(c)
            t0 = time.monotonic()
            recs = asyncio.run(loadgen.run([c.edge_url()], items, concurrency=200))
            wall = time.monotonic() - t0
            time.sleep(1.0)  # let leaders finish publishing results and releasing leases
            cmds = diff_counts(before, redis_commands(c))
            s = loadgen.summarize(recs, wall)
            per_gw: dict[str, set] = {}
            for r in recs:
                per_gw.setdefault(r["q"], set()).add(r.get("gateway"))
            burst[policy] = {
                "requests": 200, "distinct_questions": 10,
                "model_calls": sum(backend_calls(c).values()),
                "redis_commands": sum(cmds.values()), "redis_by_command": cmds,
                "redis_idle_commands_per_2s": idle,
                "gateways_per_question_mean": round(sum(map(len, per_gw.values())) / len(per_gw), 2),
                "p50_ms": round(s["p50_ms"], 1), "p99_ms": round(s["p99_ms"], 1),
                "coalesced_p50_ms": s["latency_by_outcome_p50_ms"].get("coalesced"),
                "outcomes": s["outcomes"], "errors": s["errors"],
            }
        b = burst[policy]
        print(f"  burst/{policy}: {b['model_calls']} model calls, {b['redis_commands']} redis commands, "
              f"p50 {b['p50_ms']:.0f} ms, p99 {b['p99_ms']:.0f} ms, errors {b['errors']}")
    out["burst"] = burst

    # 2. Gateway crash, with the edge as the only client entry point.
    work = make_workload(1350, seed=11)  # 30 req/s x 45 s
    with cluster_with("edge-crash", {"edge": {"enabled": True}}) as c:
        events = [(15.0, lambda: c.kill("gw-2")), (30.0, lambda: c.start("gw-2"))]
        recs = asyncio.run(loadgen.run([c.edge_url()], work, rate=30, events=events))
        crash = {
            "before (5-15 s)": phase_stats(recs, 5, 15),
            "during (15-30 s)": phase_stats(recs, 15, 30),
            "after (30-45 s)": phase_stats(recs, 30, 60),
            "total_errors": sum(r.get("status") != 200 for r in recs),
            "edge_retries": edge_counter(c, "edge_retries_total"),
            "edge_upstream_errors": edge_counter(c, "edge_upstream_errors_total"),
            "edge_midstream_errors": edge_counter(c, "edge_midstream_errors_total"),
            "answered_by_gw2_during": sum(r.get("gateway") == "gw-2" for r in recs if 16 <= r["t"] < 30),
        }
    out["gateway_crash"] = crash
    print(f"  crash: errors={crash['total_errors']} edge retries={crash['edge_retries']:.0f} "
          f"p99 during={crash['during (15-30 s)']['p99_ms']} ms")

    # 3. Overhead: exact hits only, so the gateway's work is small and the extra hop shows.
    distinct = [{"q": f"How do I {t} in Python?", "intent": None} for t in
                ["reverse a list", "sort a list", "read a file", "parse JSON", "merge dicts", "make a thread"]]
    hits = (distinct * 334)[:2000]
    with cluster_with("edge-overhead", {"edge": {"enabled": True}}) as c:
        asyncio.run(loadgen.run(c.gateway_urls(), distinct, concurrency=6))  # fill the cache
        time.sleep(0.5)
        overhead = {}
        # Short warm-up for each path first (connection pools, embedding LRU), then
        # measure direct and edge twice each, interleaved, so drift hits both equally.
        for urls in (c.gateway_urls(), [c.edge_url()]):
            asyncio.run(loadgen.run(urls, hits[:200], concurrency=8))
        runs: dict[str, list[dict]] = {"direct": [], "edge": []}
        for _ in range(2):
            for label, urls in (("direct", c.gateway_urls()), ("edge", [c.edge_url()])):
                runs[label] += asyncio.run(loadgen.run(urls, hits, concurrency=8))
        for label, recs in runs.items():
            s = loadgen.summarize(recs)
            overhead[label] = {"requests": len(recs), "p50_ms": round(s["p50_ms"], 2), "p99_ms": round(s["p99_ms"], 2),
                               "hit_rate": round(s["hit_rate"], 3), "errors": s["errors"]}
        overhead["added_p50_ms"] = round(overhead["edge"]["p50_ms"] - overhead["direct"]["p50_ms"], 2)
        overhead["added_p99_ms"] = round(overhead["edge"]["p99_ms"] - overhead["direct"]["p99_ms"], 2)
    out["overhead"] = overhead
    print(f"  overhead: +{overhead['added_p50_ms']} ms p50, +{overhead['added_p99_ms']} ms p99")
    return save("edge", out)


def _synthetic_entries(n: int, dim: int = 512, namespaces: int = 1000, seed: int = 0):
    """Entries shaped like real ones: a 512-d unit vector plus an OpenAI-style answer (~2.5 KB encoded)."""
    import numpy as np

    from llmgw.cache_node.store import Entry
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n, dim), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    words = "the quick answer explains consensus replication leases and quorum reads in a few sentences".split()
    out = []
    for i in range(n):
        q = f"synthetic question {i} about distributed caches"
        answer = f"Answer to: {q} || " + " ".join(words[(i + j) % len(words)] for j in range(24))
        resp = {"id": f"chatcmpl-{i:08x}", "object": "chat.completion", "model": "mock-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 24, "total_tokens": 36}}
        out.append(Entry(i + 1, f"ns{i % namespaces:04d}", f"k{i:012x}", q, vecs[i], resp, time.time() + 3600, ""))
    return out


def exp_wal() -> dict:
    """The C++ WAL on its own: append cost per sync mode, and recovery time vs size."""
    import tempfile

    from llmgw.cache_node.durable import Journal, encode
    from llmgw.cache_node.store import Store
    from llmgw.native import walstore

    out: dict = {"machine": sys.platform}
    entries = _synthetic_entries(100_000)
    records = [encode(e) for e in entries]
    out["record_bytes_mean"] = round(sum(map(len, records)) / len(records))

    # 1. Append throughput and latency per sync mode.
    appends = {}
    for mode, n in (("none", 20_000), ("interval", 20_000), ("always", 2_000)):
        with tempfile.TemporaryDirectory() as d:
            w = walstore.Wal(d, sync=mode, sync_interval_ms=10)
            w.recover()
            lat = []
            t0 = time.perf_counter()
            for rec in records[:n]:
                t = time.perf_counter_ns()
                w.append(rec)
                lat.append((time.perf_counter_ns() - t) / 1000)
            wall = time.perf_counter() - t0
            st = w.stats()
            w.close()
        appends[mode] = {"appends": n, "appends_per_s": round(n / wall), "p50_us": round(loadgen.pct(lat, 50), 1),
                         "p99_us": round(loadgen.pct(lat, 99), 1), "fsyncs": st["syncs"]}
        print(f"  wal append/{mode}: {appends[mode]['appends_per_s']:,}/s, p99 {appends[mode]['p99_us']} us, "
              f"{st['syncs']} fsyncs")
    out["append"] = appends

    # 2. Recovery: native read+verify vs Python rebuild (decode + dict + FAISS insert).
    #    Also the checkpoint pause at that size, since it blocks the node's event loop.
    recovery = {}
    for n in (10_000, 50_000, 100_000):
        with tempfile.TemporaryDirectory() as d:
            w = walstore.Wal(d, sync="none")
            w.recover()
            for rec in records[:n]:
                w.append(rec)
            w.close()
            log_mb = sum(f.stat().st_size for f in Path(d).iterdir()) / 2**20
            store = Store(max_entries=200_000)
            j = Journal(d, sync="none", checkpoint_mb=10_000)
            info = j.recover(store)
            j.checkpoint()
            ck = j.last_checkpoint
            j.wal.close()
        recovery[str(n)] = {"entries": info["entries"], "log_mb": round(log_mb, 1),
                            "cpp_recover_ms": info["wal_recover_ms"], "python_rebuild_ms": info["rebuild_ms"],
                            "total_ms": info["recovery_ms"], "checkpoint_pause_ms": ck["total_ms"],
                            "checkpoint_encode_ms": ck["encode_ms"], "checkpoint_write_ms": ck["write_ms"]}
        r = recovery[str(n)]
        print(f"  wal recovery/{n}: C++ {r['cpp_recover_ms']} ms + Python {r['python_rebuild_ms']} ms; "
              f"checkpoint pause {r['checkpoint_pause_ms']} ms")
    out["recovery"] = recovery
    return save("wal", out)


def exp_wal_drill() -> dict:
    """bench/timeline.py: cache-b SIGKILLed at 15 s, restarted at 30 s, durability off vs on."""
    from . import timeline
    return timeline.main()


# ---- report -----------------------------------------------------------------------
def report() -> str:
    def load(name):
        p = RESULTS / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    lines = ["# Results", "",
             "Measured on the local cluster (every service a separate process) with mock model "
             "backends (~400 ms + 8 ms/token) and the hashing embedder (threshold 0.96). "
             "Re-run `python -m bench.experiments` on your own machine for your own numbers.", ""]
    if (r := load("cache")):
        lines += ["## Caching (3,000 requests, Zipf-popular questions, 48 concurrent clients)", "",
                  "| setup | model calls | served without the model | p50 | p95 | wrong answers |", "|---|---|---|---|---|---|"]
        for k, s in r.items():
            lines.append(f"| {k} | {s['backend_calls']} | {s['served_without_model']:.1%} | {s['p50_ms']:.0f} ms | "
                         f"{s['p95_ms']:.0f} ms | {s['wrong_answers']} |")
        lines.append("")
    if (r := load("coalescing")):
        lines += ["## Coalescing (200 simultaneous requests: 10 new questions x 20 copies)", "",
                  "| coalescing | model calls | p50 | p99 |", "|---|---|---|---|"]
        for k, s in r.items():
            lines.append(f"| {k} | {s['model_calls']} | {s['p50_ms']:.0f} ms | {s['p99_ms']:.0f} ms |")
        lines.append("")
    if (r := load("failures")):
        lines += ["## Failure drills (30 req/s; broken at 15 s, fixed at 30 s)", "",
                  "| scenario | client errors | p99 before | p99 during | p99 after | served from cache during | notes |",
                  "|---|---|---|---|---|---|---|"]
        for k, s in r.items():
            b, d, a = s["before (5-15 s)"], s["during (15-30 s)"], s["after (30-45 s)"]
            notes = []
            if s["read_repairs"]:
                notes.append(f"{int(s['read_repairs'])} read repairs")
            if d["by_fallback_model"]:
                notes.append(f"{d['by_fallback_model']} answers from fallback model")
            if d["lb_retries"]:
                notes.append(f"{d['lb_retries']} requests retried on another gateway")
            if s["ratelimit_fallback_decisions"]:
                notes.append(f"{int(s['ratelimit_fallback_decisions'])} rate-limit decisions made locally")
            lines.append(f"| {k} | {s['total_errors']} | {b['p99_ms']:.0f} ms | {d['p99_ms']:.0f} ms | {a['p99_ms']:.0f} ms | "
                         f"{d['served_from_cache']:.0%} | {'; '.join(notes)} |")
        lines += ["", "p99 is high for any request the model answers (~0.7 s); cache hits are ~7 ms at the median. "
                      "The gateway-crash \"p99 before\" row includes requests still in flight at the crash: they waited "
                      "up to 3 s for the dead gateway's coalescing lease to lapse (30.7 s with the original 30 s lease).", ""]
    if (r := load("ratelimit")):
        lines += ["## Global rate limiting (limit 50/s, offered 200/s across 3 gateways)", "",
                  "| strategy | admitted per s | overshoot | limiter p50 | limiter p99 |", "|---|---|---|---|---|"]
        for k, s in r.items():
            lines.append(f"| {k} | {s['admitted_per_s']} | {s['overshoot']:+.1%} | {s['limiter_p50_ms']} ms | {s['limiter_p99_ms']} ms |")
        lines.append("")
    if (r := load("scaling")):
        cpus = r.pop("machine_cpus", "?")
        lines += [f"## Scaling out gateways (warm cache, 64 clients, {cpus}-CPU machine)", "",
                  "| gateways | throughput | p50 | p99 |", "|---|---|---|---|"]
        for k, s in r.items():
            lines.append(f"| {k} | {s['throughput_rps']} req/s | {s['p50_ms']:.0f} ms | {s['p99_ms']:.0f} ms |")
        lines += ["", f"On {cpus} CPUs every process (gateways, cache nodes, Redis, the load generator) shares the same "
                      "cores, so adding gateways can't add throughput here. Run it on a multi-core machine (or several "
                      "machines) to see gateway scaling.", ""]
    if (r := load("ring")):
        lines += ["## Consistent hashing", "", "| virtual nodes per node | busiest node vs average | quietest vs average |",
                  "|---|---|---|"]
        for s in r["balance"]:
            lines.append(f"| {s['virtual_nodes']} | {s['max_over_mean']:.2f}x | {s['min_over_mean']:.2f}x |")
        m = r["moved_when_adding_4th_node"]
        lines += ["", f"Adding a 4th cache node moves **{m['consistent_hashing']:.1%}** of namespaces with the ring "
                      f"(ideal 25%) vs **{m['hash_mod_n']:.1%}** with `hash % N`.", ""]
    if (r := load("edge")):
        lines += ["## Go edge proxy", "", "### Burst through the edge (200 simultaneous requests: 10 new questions x 20 copies)", "",
                  "| edge policy | model calls | Redis commands | gateways per question | p50 | p99 | coalesced p50 | errors |",
                  "|---|---|---|---|---|---|---|---|"]
        for k, s in r["burst"].items():
            cp = f"{s['coalesced_p50_ms']:.0f} ms" if s.get("coalesced_p50_ms") is not None else "-"
            lines.append(f"| {k} | {s['model_calls']} | {s['redis_commands']} | {s['gateways_per_question_mean']} | "
                         f"{s['p50_ms']:.0f} ms | {s['p99_ms']:.0f} ms | {cp} | {s['errors']} |")
        g = r["gateway_crash"]
        b, d, a = g["before (5-15 s)"], g["during (15-30 s)"], g["after (30-45 s)"]
        lines += ["", "### Gateway crash through the edge (30 req/s; gw-2 SIGKILLed at 15 s, restarted at 30 s)", "",
                  "| client errors | edge retries | p99 before | p99 during | p99 after |", "|---|---|---|---|---|",
                  f"| {g['total_errors']} | {int(g['edge_retries'])} | {b['p99_ms']:.0f} ms | {d['p99_ms']:.0f} ms | {a['p99_ms']:.0f} ms |"]
        o = r["overhead"]
        lines += ["", f"### Added latency ({o['direct']['requests']} exact-hit requests per path, concurrency 8)", "",
                  "| path | p50 | p99 |", "|---|---|---|",
                  f"| straight to gateways | {o['direct']['p50_ms']:.2f} ms | {o['direct']['p99_ms']:.2f} ms |",
                  f"| through the edge | {o['edge']['p50_ms']:.2f} ms | {o['edge']['p99_ms']:.2f} ms |",
                  f"| added by the edge | {o['added_p50_ms']:+.2f} ms | {o['added_p99_ms']:+.2f} ms |", ""]
    if (r := load("wal")):
        lines += ["## C++ write-ahead log (cache-node durability)", "",
                  f"### Append cost (~{r['record_bytes_mean']:,}-byte records, the size of a real entry)", "",
                  "| sync mode | appends per s | p50 | p99 | fsyncs |", "|---|---|---|---|---|"]
        for k, s in r["append"].items():
            lines.append(f"| {k} | {s['appends_per_s']:,} | {s['p50_us']} us | {s['p99_us']} us | {s['fsyncs']:,} of {s['appends']:,} appends |")
        lines += ["", "### Recovery time and checkpoint pause", "",
                  "| entries | log size | C++ read + verify | Python rebuild | total | checkpoint pause |",
                  "|---|---|---|---|---|---|"]
        for k, s in r["recovery"].items():
            lines.append(f"| {int(k):,} | {s['log_mb']} MB | {s['cpp_recover_ms']:.0f} ms | {s['python_rebuild_ms']:.0f} ms | "
                         f"{s['total_ms']:.0f} ms | {s['checkpoint_pause_ms']:.0f} ms |")
        lines.append("")
    if (p := RESULTS / "timeline_cache_crash_wal.json").exists():
        t = json.loads(p.read_text())
        lines += ["### Cache-node crash with and without the WAL (cache-b SIGKILLed at 15 s, restarted at 30 s)", "",
                  "| durability | cache-b back with | read repairs after restart | served from cache 30-45 s | p99 30-45 s | client errors |",
                  "|---|---|---|---|---|---|"]
        for k, s in t.items():
            a = s["after (30-45 s)"]
            rec = s.get("cache_b_recovery") or {}
            back = f"{s['cache_b_entries_at_restart']} entries" + (f" ({rec['recovery_ms']:.0f} ms replay)" if rec else "")
            lines.append(f"| {k.split()[-1]} | {back} | {s['read_repairs_after_restart']:.0f} | {a['served_from_cache']:.1%} | "
                         f"{a['p99_ms']:.0f} ms | {s['total_errors']} |")
        lines.append("")
    text = "\n".join(lines)
    (RESULTS / "results.md").write_text(text)
    return text


EXPERIMENTS = {"ring": exp_ring, "cache": exp_cache, "coalescing": exp_coalescing, "failures": exp_failures,
               "ratelimit": exp_ratelimit, "scaling": exp_scaling, "edge": exp_edge,
               "wal": exp_wal, "wal_drill": exp_wal_drill}


def main() -> None:
    names = sys.argv[1:] or list(EXPERIMENTS)
    for name in names:
        if name == "report":
            continue
        print(f"== {name}")
        EXPERIMENTS[name]()
    print(report())


if __name__ == "__main__":
    main()
