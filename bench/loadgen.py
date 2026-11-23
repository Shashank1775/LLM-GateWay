"""Async load generator.

* Client-side load balancing: round-robin over the gateways. A gateway that
  refuses connections or drops one mid-request is skipped for a second and the
  request is retried on the next one. That's what NGINX's proxy_next_upstream
  does in the Docker setup.
* Closed loop (`concurrency` workers) to find throughput, or open loop
  (`rate` requests/s with random Poisson gaps) to hold a steady load during
  failure tests.
* Correctness: the mock backend repeats the question in its answer, so for every
  cache hit we can check the answer belonged to the same intent.
"""
from __future__ import annotations

import asyncio
import random
import re
import time

import httpx
import numpy as np

from .workload import GT, gt_key

ANSWER_RE = re.compile(r"Answer to: (.*?) \|\|")


class Balancer:
    def __init__(self, urls: list[str], cooldown_s: float = 1.0):
        self.urls = list(urls)
        self.cooldown_s = cooldown_s
        self.down_until = {u: 0.0 for u in urls}
        self.i = 0

    def order(self) -> list[str]:
        self.i = (self.i + 1) % len(self.urls)
        rotated = self.urls[self.i:] + self.urls[: self.i]
        now = time.monotonic()
        up = [u for u in rotated if self.down_until[u] <= now]
        return up + [u for u in rotated if u not in up]  # all down? try anyway

    def mark_down(self, url: str) -> None:
        self.down_until[url] = time.monotonic() + self.cooldown_s


async def one_request(client, balancer, item, api_key, max_tokens, t_origin) -> dict:
    body = {"model": "mock-model", "messages": [{"role": "user", "content": item["q"]}],
            "temperature": 0, "max_tokens": max_tokens}
    rec = {"t": time.monotonic() - t_origin, "intent": item.get("intent"), "q": item["q"], "lb_retries": 0}
    t0 = time.perf_counter()
    for url in balancer.order():
        try:
            r = await client.post(f"{url}/v1/chat/completions", json=body,
                                  headers={"authorization": f"Bearer {api_key}"})
        except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectTimeout) as e:
            balancer.mark_down(url)
            rec["lb_retries"] += 1
            rec["error"] = type(e).__name__
            continue
        rec.pop("error", None)
        rec.update(status=r.status_code, cache=r.headers.get("x-cache"), gateway=r.headers.get("x-gateway"),
                   backend=r.headers.get("x-backend"), node=r.headers.get("x-cache-node"))
        if r.status_code == 200:
            m = ANSWER_RE.search(r.json()["choices"][0]["message"]["content"])
            answered = GT.get(gt_key(m.group(1))) if m else None
            rec["correct"] = None if answered is None or item.get("intent") is None else answered == item["intent"]
        break
    else:
        rec["status"] = 0
    rec["latency_ms"] = (time.perf_counter() - t0) * 1000
    return rec


async def run(urls: list[str], items: list[dict], *, concurrency: int | None = None, rate: float | None = None,
              api_key: str = "sk-bench", max_tokens: int = 24, timeout: float = 60.0, seed: int = 0,
              t_origin: float | None = None, events: list | None = None) -> list[dict]:
    """events: optional [(at_seconds, callable)] fired during an open-loop run."""
    balancer = Balancer(urls)
    t_origin = t_origin or time.monotonic()
    limits = httpx.Limits(max_connections=1000, max_keepalive_connections=500)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        if concurrency:
            queue = list(reversed(items))
            out: list[dict] = []

            async def worker():
                while queue:
                    out.append(await one_request(client, balancer, queue.pop(), api_key, max_tokens, t_origin))

            await asyncio.gather(*(worker() for _ in range(concurrency)))
            return out

        loop = asyncio.get_running_loop()

        async def fire(at, fn):  # failure injection runs beside the load, never pausing it
            await asyncio.sleep(max(0.0, t_origin + at - time.monotonic()))
            await loop.run_in_executor(None, fn)

        event_tasks = [asyncio.create_task(fire(at, fn)) for at, fn in (events or [])]
        rng = random.Random(seed)
        tasks = []
        next_at = 0.0
        for item in items:
            next_at += rng.expovariate(rate)
            await asyncio.sleep(max(0.0, t_origin + next_at - time.monotonic()))
            tasks.append(asyncio.create_task(one_request(client, balancer, item, api_key, max_tokens, t_origin)))
        results = list(await asyncio.gather(*tasks))
        await asyncio.gather(*event_tasks)
        return results


def pct(values, p):
    return float(np.percentile(values, p)) if values else float("nan")


def summarize(records: list[dict], wall_s: float | None = None) -> dict:
    ok = [r for r in records if r.get("status") == 200]
    by_cache: dict[str, list[float]] = {}
    for r in ok:
        by_cache.setdefault(r.get("cache") or "?", []).append(r["latency_ms"])
    sem = [r for r in ok if r.get("cache") == "hit-semantic"]
    wrong = [r for r in ok if r.get("correct") is False]
    lat = [r["latency_ms"] for r in ok]
    out = {
        "requests": len(records),
        "ok": len(ok),
        "errors": len(records) - len(ok),
        "status_counts": _count(r.get("status") for r in records),
        "outcomes": {k: len(v) for k, v in sorted(by_cache.items())},
        "hit_rate": sum(len(v) for k, v in by_cache.items() if k.startswith("hit")) / max(1, len(ok)),
        "served_without_model": sum(len(v) for k, v in by_cache.items() if k.startswith("hit") or k == "coalesced") / max(1, len(ok)),
        "semantic_hits": len(sem),
        "wrong_answers": len(wrong),
        "wrong_semantic_rate": sum(r.get("correct") is False for r in sem) / max(1, len(sem)),
        "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "p99_ms": pct(lat, 99),
        "latency_by_outcome_p50_ms": {k: round(pct(v, 50), 1) for k, v in by_cache.items()},
        "lb_retries": sum(r.get("lb_retries", 0) for r in records),
    }
    if wall_s:
        out["throughput_rps"] = len(ok) / wall_s
    return out


def _count(values) -> dict:
    d: dict = {}
    for v in values:
        d[v] = d.get(v, 0) + 1
    return d
