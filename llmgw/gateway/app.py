"""The gateway: one request's path through the system.

    1. auth             API key -> tenant
    2. rate limit       global per-tenant limit (Redis token bucket)
    3. cache keys       namespace + exact key; embed the question
    4. cache lookup     exact or semantic hit on the namespace's primary, then
                        replica (with read repair)
    5. coalescing       duplicates wait for one leader: first on this gateway
                        (in memory), then across gateways (Redis lease)
    6. model call       retries, failover, circuit breakers
    7. respond          then write to the cache (primary + replica) and publish
                        the result to any waiting followers

Every gateway is identical and stateless. Shared state lives in the cache
nodes (cached answers) and Redis (rate-limit buckets, leases). You can add or
kill gateways freely, and a load balancer in front spreads the traffic.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import httpx
import redis.asyncio as aioredis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST

from ..common import vectors
from .backends import BackendError, BackendPool
from .cache_client import CacheCluster
from .coalesce import LEASE_GONE, Coalescer
from .embeddings import make_embedder
from .keys import cache_keys
from .metrics import Metrics
from .ratelimit import RateLimiter
from .redis_guard import RedisGuard
from .sse import StreamCollector, event, stream_from_completion

log = logging.getLogger("llmgw.gateway")


async def _aiter(items):
    for x in items:
        yield x


def create_app(cfg: dict, gateway_id: str) -> FastAPI:
    g = cfg["gateway"]
    ccfg = g["cache"]
    co = g["coalescing"]
    api_keys: dict[str, str] = g["api_keys"]
    S: dict = {}
    bg: set[asyncio.Task] = set()
    inflight: dict[str, asyncio.Future] = {}  # exact_key -> local leader's future
    # Followers wait as long as a leader is alive (its lease keeps being renewed),
    # capped at the longest a model call may take.
    wait_cap_s = float(g["backends"]["deadline_s"])

    def spawn(coro) -> None:
        t = asyncio.create_task(coro)
        bg.add(t)
        t.add_done_callback(bg.discard)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        http = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=4000, max_keepalive_connections=1000),
            timeout=httpx.Timeout(10.0, connect=1.0),
        )
        rto = float(cfg["redis"].get("timeout_s", 0.5))
        # After Redis restarts, every pooled connection is dead. Reconnect once on
        # a broken connection instead of counting each stale one as a failure.
        rclient = aioredis.from_url(
            cfg["redis"]["url"], socket_timeout=rto, socket_connect_timeout=rto,
            retry=Retry(NoBackoff(), 1), retry_on_error=[RedisConnectionError],
        )
        guard = RedisGuard(rclient, int(g["redis_guard"]["failure_threshold"]), float(g["redis_guard"]["cooldown_s"]))
        metrics = Metrics(gateway_id, g.get("log_dir"))
        embedder = make_embedder(cfg["embeddings"])
        cache = CacheCluster(cfg, http, metrics)
        await cache.start()
        limiter = RateLimiter(cfg, guard, metrics)
        await limiter.start()
        S.update(
            http=http,
            redis=rclient,
            guard=guard,
            metrics=metrics,
            embedder=embedder,
            # One thread: model inference stays off the event loop, and the
            # embedder's LRU is never touched by two threads at once.
            embed_pool=ThreadPoolExecutor(max_workers=1),
            cache=cache,
            limiter=limiter,
            coalescer=Coalescer(guard, gateway_id, co["lease_ms"], co["poll_ms"], co["result_ttl_ms"]),
            backends=BackendPool(cfg, http, metrics),
            # Changing the embedder or cache_version changes every namespace,
            # so old vectors are never compared with new ones.
            salt=f"{cfg['cache_version']}|{embedder.name}|{embedder.dim}",
        )
        log.info("gateway %s up: embedder=%s rate_limit=%s", gateway_id, embedder.name, limiter.mode)
        try:
            yield
        finally:
            await limiter.stop()
            await cache.stop()
            if bg:
                await asyncio.wait(bg, timeout=2)
            await http.aclose()
            await rclient.aclose()
            S["embed_pool"].shutdown(wait=False)
            metrics.close()

    app = FastAPI(title=f"llm-gateway {gateway_id}", lifespan=lifespan)

    # ---- helpers -------------------------------------------------------------
    def tenant_of(request: Request) -> str | None:
        auth = request.headers.get("authorization", "")
        key = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        return api_keys.get(key)

    def base_headers(rid: str) -> dict:
        return {"x-request-id": rid, "x-gateway": gateway_id}

    def error(status: int, message: str, rid: str, extra: dict | None = None) -> JSONResponse:
        return JSONResponse(
            {"error": {"message": message, "type": "gateway_error"}},
            status_code=status,
            headers={**base_headers(rid), **(extra or {})},
        )

    def finish(rec: dict, t0: float) -> None:
        rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        rec["ts"] = time.time()
        S["metrics"].observe(rec)

    def respond_with(comp: dict, rid: str, stream: bool, headers: dict):
        comp = {**comp, "id": f"chatcmpl-{rid}", "created": int(time.time())}
        if stream:
            return StreamingResponse(_aiter(stream_from_completion(comp)), media_type="text/event-stream", headers=headers)
        return JSONResponse(comp, headers=headers)

    async def embed(text: str):
        embedder = S["embedder"]
        if embedder.heavy:
            return await asyncio.get_running_loop().run_in_executor(S["embed_pool"], embedder.embed, text)
        return embedder.embed(text)

    # ---- the main endpoint -----------------------------------------------------
    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        t0 = time.perf_counter()
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        tenant = tenant_of(request)
        rec: dict = {"rid": rid, "gw": gateway_id, "tenant": tenant}
        if tenant is None:
            rec.update(outcome="unauthorized", status=401)
            finish(rec, t0)
            return error(401, "invalid API key", rid)
        try:
            body = await request.json()
        except ValueError:
            rec.update(outcome="bad_request", status=400)
            finish(rec, t0)
            return error(400, "body must be JSON", rid)
        stream = bool(body.get("stream"))
        rec["stream"] = stream

        # 2. rate limit
        t_rl = time.perf_counter()
        allowed, retry_after = await S["limiter"].allow(tenant)
        rec["rl_ms"] = round((time.perf_counter() - t_rl) * 1000, 3)
        if not allowed:
            rec.update(outcome="rate_limited", status=429)
            finish(rec, t0)
            return error(429, "rate limit exceeded", rid, {"retry-after": str(max(1, math.ceil(retry_after)))})

        # 3. cache keys + embedding
        cache_control = request.headers.get("cache-control", "").lower()
        keys = None
        if ccfg["enabled"]:
            keys = cache_keys(tenant, body, max_temperature=float(ccfg["max_cacheable_temperature"]), salt=S["salt"])
        use_cache = keys is not None and "no-cache" not in cache_control
        may_store = keys is not None and "no-store" not in cache_control
        vec_b64 = None
        if keys is not None and ccfg["semantic"]:
            vec_b64 = vectors.encode(await embed(keys.query_text))
        if keys is not None:
            rec["ns"] = keys.namespace

        # 4. cache lookup
        if use_cache:
            hit = await S["cache"].lookup(
                keys,
                vec_b64 if ccfg["semantic"] else None,
                float(ccfg["similarity_threshold"]) if ccfg["semantic"] else None,
                bool(ccfg["exact"]),
                rid,
            )
            if hit is not None:
                outcome = f"hit_{hit.kind}"
                rec.update(outcome=outcome, status=200, similarity=round(hit.similarity, 4),
                           cache_node=hit.node, from_replica=hit.from_replica)
                finish(rec, t0)
                headers = {**base_headers(rid), "x-cache": outcome.replace("_", "-"),
                           "x-cache-similarity": f"{hit.similarity:.4f}", "x-cache-node": hit.node}
                return respond_with(hit.response, rid, stream, headers)

        # 5a. local coalescing: duplicates that land on this gateway wait on one
        # in-memory future, so only one request per gateway talks to Redis.
        local = None
        if use_cache and co["enabled"]:
            waiting = inflight.get(keys.exact_key)
            if waiting is not None:
                try:
                    comp = await asyncio.wait_for(asyncio.shield(waiting), wait_cap_s)
                except asyncio.TimeoutError:
                    comp = None
                if comp is not None:
                    rec.update(outcome="coalesced", status=200, coalesced="local")
                    finish(rec, t0)
                    return respond_with(comp, rid, stream, {**base_headers(rid), "x-cache": "coalesced"})
                # the local leader failed: carry on and try ourselves
            if keys.exact_key not in inflight:
                local = asyncio.get_running_loop().create_future()
                inflight[keys.exact_key] = local

        def settle(comp: dict | None) -> None:
            """Hand the result (or None on failure) to local followers. Idempotent."""
            if local is None:
                return
            if not local.done():
                local.set_result(comp)
            if inflight.get(keys.exact_key) is local:
                del inflight[keys.exact_key]

        handed_to_stream = False
        try:
            # 5b. global coalescing: one leader per exact question across all gateways
            lease = None
            renewer = None
            lease_state = {"done": False}  # set once the lease is published or released
            coalescer = S["coalescer"]
            if local is not None:
                for _ in range(3):
                    role, token = await coalescer.try_lead(keys.exact_key)
                    if role == "leader":
                        recent = await coalescer.recent_result(keys.exact_key)
                        if recent is not None:  # a leader finished a moment ago
                            spawn(coalescer.release(keys.exact_key, token))
                            settle(recent)
                            rec.update(outcome="coalesced", status=200, coalesced="global")
                            finish(rec, t0)
                            return respond_with(recent, rid, stream, {**base_headers(rid), "x-cache": "coalesced"})
                        lease = token
                        renewer = asyncio.create_task(coalescer.hold(keys.exact_key, token))
                        break
                    if role != "follower":
                        break  # Redis unavailable: no coalescing, call the model ourselves
                    result = await coalescer.wait(keys.exact_key, wait_cap_s)
                    if isinstance(result, dict):
                        settle(result)
                        rec.update(outcome="coalesced", status=200, coalesced="global")
                        finish(rec, t0)
                        return respond_with(result, rid, stream, {**base_headers(rid), "x-cache": "coalesced"})
                    if result != LEASE_GONE:
                        break  # waited too long or lost Redis: call the model ourselves
                    # LEASE_GONE: the leader failed; loop and try to become the leader
            rec["leader"] = lease is not None
            outcome = "miss" if keys is not None else "uncacheable"
            if keys is not None and not use_cache:
                outcome = "bypass"
            ttl = float(ccfg["ttl_s"])

            def stop_renewing():
                if renewer is not None:
                    renewer.cancel()

            def release_lease():
                stop_renewing()
                if lease and not lease_state["done"]:
                    lease_state["done"] = True
                    spawn(coalescer.release(keys.exact_key, lease))

            def publish_lease(comp: dict):
                stop_renewing()
                if lease and not lease_state["done"]:
                    lease_state["done"] = True
                    spawn(coalescer.publish(keys.exact_key, lease, comp))

            # 6. model call (non-streaming)
            if not stream:
                try:
                    comp, backend_id, failed = await S["backends"].complete(body, rid)
                except BackendError as e:
                    release_lease()
                    rec.update(outcome="backend_error", status=e.status, error=e.detail[:200])
                    finish(rec, t0)
                    return error(e.status if e.status >= 400 else 502, e.detail, rid)
                settle(comp)
                publish_lease(comp)
                if may_store:
                    await S["cache"].store(keys, vec_b64, comp, ttl, rid)  # inline or background per config
                rec.update(outcome=outcome, status=200, backend=backend_id, failed_backends=failed)
                finish(rec, t0)
                headers = {**base_headers(rid), "x-cache": outcome, "x-backend": backend_id}
                return JSONResponse(comp, headers=headers)

            # 6b. model call (streaming): relay chunks as they arrive, rebuild the
            # full answer on the side, cache it once the stream completes.
            try:
                upstream, backend_id, failed = await S["backends"].open_stream(body, rid)
            except BackendError as e:
                release_lease()
                rec.update(outcome="backend_error", status=e.status, error=e.detail[:200])
                finish(rec, t0)
                return error(e.status if e.status >= 400 else 502, e.detail, rid)

            collector = StreamCollector()

            async def relay():
                ok = False
                try:
                    async for chunk in upstream.chunks():
                        collector.feed(chunk)
                        yield chunk
                    ok = collector.done
                except (httpx.HTTPError, asyncio.TimeoutError) as e:
                    S["backends"].report_failure(backend_id)
                    yield event({"error": {"message": f"upstream stream broke: {type(e).__name__}"}})
                finally:
                    spawn(upstream.aclose())
                    comp = collector.completion(rid, body.get("model")) if ok else None
                    settle(comp)
                    if comp:
                        publish_lease(comp)
                    else:
                        release_lease()
                    if comp and may_store:
                        spawn(S["cache"].store(keys, vec_b64, comp, ttl, rid))
                    rec.update(outcome=outcome if ok else "stream_error", status=200, backend=backend_id,
                               failed_backends=failed)
                    finish(rec, t0)

            handed_to_stream = True
            headers = {**base_headers(rid), "x-cache": outcome, "x-backend": backend_id}
            return StreamingResponse(relay(), media_type="text/event-stream", headers=headers)
        finally:
            if not handed_to_stream:
                settle(None)  # no-op if a result was already handed over
                if lease is not None and not lease_state["done"]:
                    release_lease()  # unexpected exit: don't leave followers waiting

    # ---- operational endpoints -----------------------------------------------------
    @app.get("/health")
    async def health():
        return {"ok": True, "gateway": gateway_id}

    @app.get("/metrics")
    async def metrics():
        return Response(S["metrics"].render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/stats")
    async def stats():
        cache: CacheCluster = S["cache"]
        return {
            "gateway": gateway_id,
            "ring": sorted(cache.up),
            "cache_nodes_down": sorted(set(cache.urls) - cache.up),
            "backends": S["backends"].states(),
            "redis": "ok" if S["guard"].healthy else "unavailable",
            "rate_limit_mode": S["limiter"].mode,
            "embedder": S["embedder"].name,
        }

    return app
