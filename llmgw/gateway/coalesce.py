"""Request coalescing ("single flight") across gateways.

If 50 people ask the same new question at the same moment, the cache is still
empty for all 50, and without coalescing the model gets called 50 times. Here
the first gateway to grab a lease in Redis becomes the leader and calls the
model. Every other gateway waits for the leader's result.

    SET lease:<key> <token> NX PX <lease_ms>    only one caller can win this

* The leader writes the result to result:<key>, then deletes its lease. It only
  deletes the lease if it still holds it (compare-and-delete), so a slow leader
  whose lease expired can't delete a newer leader's lease.
* Followers poll result:<key> and the lease together, atomically (MULTI), with
  a backoff from 20 ms up to 100 ms. If the lease is gone and there's no
  result, the leader failed or crashed, and a follower takes over as the new
  leader.
* There are two levels. Duplicates that land on the same gateway wait on an
  in-memory future (see app.py), so only one request per gateway talks to
  Redis, however big the burst.
* Leases are short (3 s by default), and the leader renews its lease every
  lease/3 while the model call runs. A slow call keeps its lease. A leader that
  crashed stops renewing, so its lease lapses within about 3 s and a follower
  takes over. (The first version used one long 30 s lease. A gateway crash then
  left followers waiting 30 s, and the failure drill caught it.)
* If Redis is down, coalescing switches off and every gateway calls the model
  itself. The answers are still correct, just more expensive.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid

from .redis_guard import RedisGuard, RedisUnavailable

LEASE_GONE = "lease_gone"
TIMEOUT = "timeout"
UNAVAILABLE = "unavailable"

RENEW_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""

RELEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""


class Coalescer:
    def __init__(self, guard: RedisGuard, gateway_id: str, lease_ms: int, poll_ms: int, result_ttl_ms: int):
        self.guard = guard
        self.gateway_id = gateway_id
        self.lease_ms = int(lease_ms)
        self.poll_s = poll_ms / 1000.0
        self.result_ttl_ms = int(result_ttl_ms)
        self._release = guard.client.register_script(RELEASE_LUA)
        self._renew = guard.client.register_script(RENEW_LUA)

    async def try_lead(self, key: str) -> tuple[str, str | None]:
        """Returns ("leader", token), ("follower", None) or ("unavailable", None)."""
        token = f"{self.gateway_id}:{uuid.uuid4().hex[:10]}"
        try:
            won = await self.guard.run(
                lambda r: r.set(f"lease:{key}", token, nx=True, px=self.lease_ms)
            )
        except RedisUnavailable:
            return UNAVAILABLE, None
        return ("leader", token) if won else ("follower", None)

    async def hold(self, key: str, token: str) -> None:
        """Keep renewing our lease while the model call runs (cancel to stop)."""
        while True:
            await asyncio.sleep(self.lease_ms / 3000)
            try:
                still_ours = await self.guard.run(
                    lambda r: self._renew(keys=[f"lease:{key}"], args=[token, self.lease_ms])
                )
            except RedisUnavailable:
                continue
            if not still_ours:
                return  # it expired and someone else leads now

    async def recent_result(self, key: str) -> dict | None:
        """A leader that just won checks this first: another leader may have
        finished moments ago, before its cache write landed."""
        try:
            raw = await self.guard.run(lambda r: r.get(f"result:{key}"))
        except RedisUnavailable:
            return None
        return json.loads(raw) if raw else None

    async def publish(self, key: str, token: str, response: dict) -> None:
        async def op(r):
            await r.set(f"result:{key}", json.dumps(response), px=self.result_ttl_ms)
            await self._release(keys=[f"lease:{key}"], args=[token])

        try:
            await self.guard.run(op)
        except RedisUnavailable:
            pass

    async def release(self, key: str, token: str) -> None:
        try:
            await self.guard.run(lambda r: self._release(keys=[f"lease:{key}"], args=[token]))
        except RedisUnavailable:
            pass

    async def wait(self, key: str, timeout_s: float) -> dict | str:
        deadline = time.monotonic() + timeout_s

        async def check(r):
            pipe = r.pipeline(transaction=True)
            pipe.get(f"result:{key}")
            pipe.exists(f"lease:{key}")
            return await pipe.execute()

        delay = self.poll_s
        while time.monotonic() < deadline:
            try:
                raw, lease_exists = await self.guard.run(check)
            except RedisUnavailable:
                return UNAVAILABLE
            if raw:
                return json.loads(raw)
            if not lease_exists:
                return LEASE_GONE
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 0.1)  # back off: a model call takes hundreds of ms anyway
        return TIMEOUT
