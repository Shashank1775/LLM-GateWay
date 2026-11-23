"""Per-API-key rate limiting that holds across every gateway.

A limit of 50 requests/s must mean 50 total, not 50 per gateway, or adding
gateways would quietly raise everyone's quota. Two strategies:

redis (exact): a token bucket stored in Redis and updated by a Lua script.
    The script runs atomically inside Redis, so two gateways can't both spend
    the last token. It uses Redis's own clock (TIME), so clock differences
    between gateway machines don't matter. Cost: one Redis round trip per request.

local_sync (approximate): each gateway counts locally and pushes its count to
    Redis every `sync_interval_s`. No Redis call on the request path, but
    between syncs a gateway can't see what the others admitted, so the cluster
    can briefly let through more than the limit. The overshoot grows with the
    sync interval and the number of gateways.

If Redis is unreachable, `on_redis_failure` decides:
    local_share  each gateway enforces limit / number_of_gateways on its own
                 (keeps serving, roughly right). The default.
    allow        stop limiting (fail open).
    deny         reject everything (fail closed).
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from .redis_guard import RedisGuard, RedisUnavailable

TOKEN_BUCKET_LUA = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local s = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(s[1])
local ts = tonumber(s[2])
if tokens == nil then
  tokens = burst
  ts = now
end
tokens = math.min(burst, tokens + math.max(0, now - ts) * rate / 1000)
local allowed = 0
local retry_ms = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_ms = math.ceil((cost - tokens) * 1000 / rate)
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('PEXPIRE', KEYS[1], math.ceil(burst * 1000 / rate) + 1000)
return {allowed, retry_ms}
"""


class LocalTokenBucket:
    def __init__(self, rate: float, burst: float, clock=time.monotonic):
        self.rate = rate
        self.burst = burst
        self.clock = clock
        self.tokens = burst
        self.ts = clock()

    def allow(self, cost: float = 1.0) -> tuple[bool, float]:
        now = self.clock()
        self.tokens = min(self.burst, self.tokens + (now - self.ts) * self.rate)
        self.ts = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0
        return False, (cost - self.tokens) / self.rate


@dataclass
class _Window:
    window: int = -1
    synced_global: int = 0  # cluster-wide count for this window, as of the last sync
    unsynced: int = 0  # admitted here since the last sync


class RateLimiter:
    def __init__(self, cfg: dict, guard: RedisGuard, metrics=None):
        rl = cfg["gateway"]["rate_limit"]
        self.mode = rl["mode"]
        self.rate = float(rl["requests_per_s"])
        self.burst = float(rl["burst"])
        self.sync_interval = float(rl["sync_interval_s"])
        self.on_failure = rl["on_redis_failure"]
        self.n_gateways = max(1, len(cfg["gateways"]))
        self.guard = guard
        self.metrics = metrics
        self._script = guard.client.register_script(TOKEN_BUCKET_LUA)
        self._fallback: dict[str, LocalTokenBucket] = {}
        self._windows: dict[str, _Window] = {}
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        if self.mode == "local_sync":
            self._task = asyncio.create_task(self._sync_loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()

    async def allow(self, tenant: str) -> tuple[bool, float]:
        """Returns (allowed, seconds until a retry could succeed)."""
        if self.mode == "off":
            return True, 0.0
        if self.mode == "redis":
            try:
                allowed, retry_ms = await self.guard.run(
                    lambda r: self._script(keys=[f"rl:{tenant}"], args=[self.rate, self.burst, 1])
                )
                return bool(allowed), retry_ms / 1000.0
            except RedisUnavailable:
                return self._fallback_allow(tenant)
        if self.mode == "local_sync":
            if not self.guard.healthy:
                return self._fallback_allow(tenant)
            return self._local_allow(tenant)
        raise ValueError(f"unknown rate_limit mode {self.mode!r}")

    def _fallback_allow(self, tenant: str) -> tuple[bool, float]:
        if self.metrics:
            self.metrics.limiter_fallback.inc()
        if self.on_failure == "allow":
            return True, 0.0
        if self.on_failure == "deny":
            return False, 1.0
        bucket = self._fallback.get(tenant)
        if bucket is None:
            bucket = LocalTokenBucket(self.rate / self.n_gateways, max(1.0, self.burst / self.n_gateways))
            self._fallback[tenant] = bucket
        return bucket.allow()

    def _local_allow(self, tenant: str) -> tuple[bool, float]:
        now = time.time()
        w = int(now)  # fixed 1-second windows
        st = self._windows.setdefault(tenant, _Window())
        if st.window != w:
            st.window, st.synced_global, st.unsynced = w, 0, 0
        if st.synced_global + st.unsynced < self.rate:
            st.unsynced += 1
            return True, 0.0
        return False, (w + 1) - now

    async def _sync_loop(self) -> None:
        while True:
            await asyncio.sleep(self.sync_interval)
            for tenant, st in list(self._windows.items()):
                window, delta = st.window, st.unsynced
                key = f"rlw:{tenant}:{window}"

                async def push(r, key=key, delta=delta):
                    pipe = r.pipeline(transaction=False)
                    pipe.incrby(key, delta)
                    pipe.expire(key, 5)
                    total, _ = await pipe.execute()
                    return int(total)

                try:
                    total = await self.guard.run(push)
                except RedisUnavailable:
                    continue
                if st.window == window:  # the window may have rolled over meanwhile
                    st.synced_global = total
                    st.unsynced -= delta
