import asyncio
import uuid

import redis.asyncio as aioredis

from llmgw import config as C
from llmgw.gateway.ratelimit import LocalTokenBucket, RateLimiter
from llmgw.gateway.redis_guard import RedisGuard


def make(redis_url, n_gateways=3, **rl):
    cfg = C.load(None)
    cfg["redis"]["url"] = redis_url
    cfg["gateway"]["rate_limit"].update(rl)
    cfg["gateways"] = [{"id": f"g{i}", "url": f"http://x:{i}"} for i in range(n_gateways)]
    client = aioredis.from_url(redis_url)
    return cfg, RedisGuard(client, 1, 0.5)


def test_local_token_bucket():
    t = [0.0]
    b = LocalTokenBucket(rate=10, burst=5, clock=lambda: t[0])
    assert sum(b.allow()[0] for _ in range(10)) == 5  # burst
    t[0] += 0.5  # +5 tokens
    assert sum(b.allow()[0] for _ in range(10)) == 5
    ok, retry = b.allow()
    assert not ok and 0 < retry <= 0.1


def test_redis_bucket_is_shared_by_all_gateways(redis_url):
    async def run():
        cfg, guard = make(redis_url, mode="redis", requests_per_s=1, burst=20)
        limiters = [RateLimiter(cfg, guard) for _ in range(3)]  # three "gateways"
        tenant = f"t-{uuid.uuid4().hex[:6]}"
        results = await asyncio.gather(*(limiters[i % 3].allow(tenant) for i in range(60)))
        allowed = sum(ok for ok, _ in results)
        assert allowed == 20  # exactly the burst, no matter which gateway asked
        assert all(retry > 0 for ok, retry in results if not ok)
        await guard.client.aclose()

    asyncio.run(run())


def test_falls_back_to_local_share_when_redis_is_down():
    async def run():
        cfg, guard = make("redis://127.0.0.1:1/0", n_gateways=4, mode="redis", requests_per_s=40, burst=40,
                          on_redis_failure="local_share")
        lim = RateLimiter(cfg, guard)
        results = [await lim.allow("t") for _ in range(30)]
        assert sum(ok for ok, _ in results) == 10  # 40 / 4 gateways
        await guard.client.aclose()

    asyncio.run(run())


def test_fail_open_and_fail_closed():
    async def run(policy):
        cfg, guard = make("redis://127.0.0.1:1/0", mode="redis", on_redis_failure=policy)
        lim = RateLimiter(cfg, guard)
        ok, _ = await lim.allow("t")
        await guard.client.aclose()
        return ok

    assert asyncio.run(run("allow")) is True
    assert asyncio.run(run("deny")) is False


def test_local_sync_converges_on_the_global_count(redis_url):
    async def run():
        cfg, guard = make(redis_url, mode="local_sync", requests_per_s=30, sync_interval_s=0.05)
        a, b = RateLimiter(cfg, guard), RateLimiter(cfg, guard)
        await a.start()
        await b.start()
        tenant = f"t-{uuid.uuid4().hex[:6]}"
        # wait for the start of a fresh 1-second window
        import time as _t
        await asyncio.sleep(1 - (_t.time() % 1) + 0.01)
        admitted = 0
        for i in range(200):
            ok, _ = await (a if i % 2 else b).allow(tenant)
            admitted += ok
            await asyncio.sleep(0.002)
        await a.stop()
        await b.stop()
        await guard.client.aclose()
        return admitted

    admitted = asyncio.run(run())
    assert 30 <= admitted <= 45  # the limit, plus a small overshoot between syncs
