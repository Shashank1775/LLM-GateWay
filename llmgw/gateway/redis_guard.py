"""Every Redis call goes through one circuit breaker.

Redis is only used for coordination (rate limits and coalescing leases). If it
is down, the gateway must keep serving, and it must not wait on a timeout for
every request. After one failure the breaker opens for `cooldown_s`, calls fail
instantly, and callers use their fallbacks. Then one trial call checks whether
Redis is back.
"""
from __future__ import annotations

import asyncio

import redis.exceptions

from .breaker import OPEN, CircuitBreaker


class RedisUnavailable(Exception):
    pass


class RedisGuard:
    def __init__(self, client, failure_threshold: int = 1, cooldown_s: float = 1.0):
        self.client = client
        self.breaker = CircuitBreaker(failure_threshold, cooldown_s)

    @property
    def healthy(self) -> bool:
        return self.breaker.state != OPEN

    async def run(self, op):
        """op: async function taking the redis client."""
        if not self.breaker.allow():
            raise RedisUnavailable("redis circuit open")
        try:
            result = await op(self.client)
        except (redis.exceptions.RedisError, OSError, asyncio.TimeoutError) as e:
            self.breaker.record_failure()
            raise RedisUnavailable(str(e)) from e
        self.breaker.record_success()
        return result
