"""The gateway's view of the distributed cache: membership, placement,
replication and read repair.

Placement: namespace -> consistent-hash ring -> [primary, replica].

Membership: each gateway runs its own failure detector, using two signals:
  active   GET /health on every cache node every `health_interval_s`
  passive  a failed lookup or write counts as a failed check, so a crashed
           node leaves the ring quickly under traffic
A node leaves the ring after `fail_after` failures in a row and rejoins after
`rise_after` successes in a row (so one flaky check can't make it flap).

Gateways don't coordinate their views. For a moment two gateways can disagree
about who's in the ring. For a cache that's acceptable: the worst case is a
miss (one extra model call) or an entry written to a different node. Nothing
returns a wrong answer, so no consensus protocol is needed.

Reads: try the primary, then the replica. If the replica has the entry but the
primary didn't (say the primary just restarted empty), copy it back to the
primary in the background. That's read repair: hot entries heal themselves
without a separate resync job.

Writes: to every node in the placement, in parallel. With write_mode
"background" they happen after the client already has its answer, so cache
writes never add latency. "inline" waits for them first (read-your-writes).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import httpx

from .keys import CacheKeys
from .ring import HashRing

log = logging.getLogger("llmgw.cache")


@dataclass
class CacheHit:
    kind: str  # "exact" | "semantic"
    similarity: float
    node: str
    from_replica: bool
    response: dict


class CacheCluster:
    def __init__(self, cfg: dict, http: httpx.AsyncClient, metrics):
        g = cfg["gateway"]
        self.urls = {n["id"]: n["url"].rstrip("/") for n in cfg["cache_nodes"]}
        self.replication_factor = int(g["ring"]["replication_factor"])
        self.read_repair = bool(g["ring"]["read_repair"])
        # Start optimistic (every node in the ring); health checks correct it.
        self.ring = HashRing(self.urls, int(g["ring"]["virtual_nodes"]))
        self.up: set[str] = set(self.urls)
        self.fails = {n: 0 for n in self.urls}
        self.rises = {n: 0 for n in self.urls}
        m = g["membership"]
        self.interval = float(m["health_interval_s"])
        self.fail_after = int(m["fail_after"])
        self.rise_after = int(m["rise_after"])
        self.timeout = float(g["cache"]["request_timeout_s"])
        self.write_mode = g["cache"]["write_mode"]
        self.http = http
        self.metrics = metrics
        self.metrics.ring_nodes.set(len(self.up))
        self._task: asyncio.Task | None = None
        self._bg: set[asyncio.Task] = set()

    # ---- lifecycle -------------------------------------------------------
    async def start(self) -> None:
        self._task = asyncio.create_task(self._health_loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
        if self._bg:
            await asyncio.wait(self._bg, timeout=2)

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    # ---- membership ------------------------------------------------------
    def placement(self, namespace: str) -> list[str]:
        return self.ring.lookup(namespace, self.replication_factor)

    def _mark_down(self, node: str) -> None:
        if node in self.up:
            self.up.discard(node)
            self.ring.remove(node)
            self.metrics.membership.labels(node, "down").inc()
            self.metrics.ring_nodes.set(len(self.up))
            log.warning("cache node %s marked DOWN; ring is now %s", node, sorted(self.up))

    def _mark_up(self, node: str) -> None:
        if node not in self.up:
            self.up.add(node)
            self.ring.add(node)
            self.metrics.membership.labels(node, "up").inc()
            self.metrics.ring_nodes.set(len(self.up))
            log.warning("cache node %s back UP; ring is now %s", node, sorted(self.up))

    def report_failure(self, node: str) -> None:
        self.metrics.cache_node_errors.labels(node).inc()
        self.rises[node] = 0
        self.fails[node] += 1
        if self.fails[node] >= self.fail_after:
            self._mark_down(node)

    async def _health_loop(self) -> None:
        while True:
            await asyncio.gather(*(self._check(n) for n in self.urls))
            await asyncio.sleep(self.interval)

    async def _check(self, node: str) -> None:
        try:
            r = await self.http.get(f"{self.urls[node]}/health", timeout=self.timeout)
            ok = r.status_code == 200
        except httpx.HTTPError:
            ok = False
        if not ok:
            self.report_failure(node)
            return
        self.fails[node] = 0
        if node not in self.up:
            self.rises[node] += 1
            if self.rises[node] >= self.rise_after:
                self.rises[node] = 0
                self._mark_up(node)

    # ---- data path ---------------------------------------------------------
    async def _post(self, node: str, path: str, payload: dict, rid: str) -> dict:
        r = await self.http.post(
            f"{self.urls[node]}{path}", json=payload, headers={"x-request-id": rid}, timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    async def lookup(
        self, keys: CacheKeys, vector_b64: str | None, threshold: float | None, exact: bool, rid: str
    ) -> CacheHit | None:
        nodes = self.placement(keys.namespace)
        missed: list[str] = []  # nodes that answered "miss": read-repair targets
        for i, node in enumerate(nodes):
            payload = {
                "namespace": keys.namespace,
                "exact_key": keys.exact_key if exact else None,
                "vector": vector_b64,
                "threshold": threshold,
                "guard": keys.guard,
                "include_entry": self.read_repair and i > 0,
            }
            try:
                res = await self._post(node, "/lookup", payload, rid)
            except (httpx.HTTPError, ValueError):
                self.report_failure(node)
                continue
            if res.get("hit"):
                if missed and res.get("entry"):
                    self._spawn(self._repair(missed, keys.namespace, res["entry"], rid))
                return CacheHit(res["kind"], float(res.get("similarity", 1.0)), node, i > 0, res["response"])
            missed.append(node)
        return None

    async def _repair(self, nodes: list[str], namespace: str, entry: dict, rid: str) -> None:
        payload = {"namespace": namespace, **entry}
        for node in nodes:
            try:
                await self._post(node, "/put", payload, rid)
                self.metrics.read_repairs.inc()
            except (httpx.HTTPError, ValueError):
                self.report_failure(node)

    async def store(
        self, keys: CacheKeys, vector_b64: str | None, response: dict, ttl_s: float, rid: str
    ) -> None:
        payload = {
            "namespace": keys.namespace,
            "exact_key": keys.exact_key,
            "query": keys.query_text,
            "guard": keys.guard,
            "vector": vector_b64,
            "response": response,
            "ttl_s": ttl_s,
        }

        async def put(node: str) -> None:
            try:
                await self._post(node, "/put", payload, rid)
            except (httpx.HTTPError, ValueError):
                self.report_failure(node)

        async def write_all() -> None:
            await asyncio.gather(*(put(n) for n in self.placement(keys.namespace)))

        if self.write_mode == "inline":
            await write_all()
        else:
            self._spawn(write_all())
