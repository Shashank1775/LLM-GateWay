"""Run the experiments and write results/results.md.

    python -m bench.experiments                 # everything (~8 minutes)
    python -m bench.experiments cache failures  # just some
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
    text = "\n".join(lines)
    (RESULTS / "results.md").write_text(text)
    return text


EXPERIMENTS = {"ring": exp_ring, "cache": exp_cache, "coalescing": exp_coalescing, "failures": exp_failures,
               "ratelimit": exp_ratelimit, "scaling": exp_scaling}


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
