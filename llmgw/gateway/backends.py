"""Calling model backends: retries, failover and circuit breakers.

Each attempt goes to the highest-priority backend whose circuit allows it and
that hasn't failed this request yet. Failures that might succeed elsewhere
(connection errors, timeouts, 429, 5xx) are retried, after a randomized
exponential backoff ("full jitter": sleep a random time between 0 and
base * 2^attempt). The randomness keeps every gateway from retrying in lockstep
and hammering a recovering backend. A 4xx other than 429 is the client's fault,
so it's returned immediately.

Streaming: a request can only be retried before the first byte has been sent
to the client. After that, a failure ends the stream with an error event.
"""
from __future__ import annotations

import asyncio
import random
import time

import httpx

from .breaker import CircuitBreaker

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class BackendError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class _Retryable(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class Backend:
    def __init__(self, id: str, url: str, priority: int, breaker: CircuitBreaker):
        self.id = id
        self.url = url
        self.priority = priority
        self.breaker = breaker


class Upstream:
    """An open streaming response whose first chunk has already arrived."""

    def __init__(self, resp: httpx.Response, it, first: bytes):
        self.resp = resp
        self.it = it
        self.first = first

    async def chunks(self):
        if self.first:
            yield self.first
        async for chunk in self.it:
            yield chunk

    async def aclose(self) -> None:
        await self.resp.aclose()


class BackendPool:
    def __init__(self, cfg: dict, http: httpx.AsyncClient, metrics):
        b = cfg["gateway"]["backends"]
        br = b["breaker"]
        self.backends = sorted(
            (
                Backend(
                    e["id"],
                    e["url"].rstrip("/"),
                    int(e.get("priority", 0)),
                    CircuitBreaker(int(br["failure_threshold"]), float(br["cooldown_s"])),
                )
                for e in cfg["backends"]
            ),
            key=lambda x: x.priority,
        )
        self.by_id = {x.id: x for x in self.backends}
        self.retries = int(b["retries"])
        self.backoff_base = float(b["backoff_base_ms"]) / 1000
        self.backoff_max = float(b["backoff_max_ms"]) / 1000
        self.timeout = httpx.Timeout(float(b["attempt_timeout_s"]), connect=float(b["connect_timeout_s"]))
        self.first_byte_timeout = float(b["first_byte_timeout_s"])
        self.deadline = float(b["deadline_s"])
        self.http = http
        self.metrics = metrics

    def states(self) -> dict[str, str]:
        return {x.id: x.breaker.state for x in self.backends}

    def report_failure(self, backend_id: str) -> None:
        self.by_id[backend_id].breaker.record_failure()
        self.metrics.backend_calls.labels(backend_id, "stream_broken").inc()

    def _pick(self, tried: set[str]) -> Backend | None:
        for b in self.backends:
            if b.id not in tried and b.breaker.allow():
                return b
        return None

    async def _with_failover(self, op, rid: str):
        deadline = time.monotonic() + self.deadline
        tried: set[str] = set()
        failed: list[str] = []
        last: BackendError | None = None
        for attempt in range(self.retries + 1):
            b = self._pick(tried)
            if b is None and tried:  # every backend tried once: allow another round
                tried.clear()
                b = self._pick(tried)
            if b is None:
                last = BackendError(503, "no model backend available (all circuits open)")
                break
            tried.add(b.id)
            try:
                result = await op(b)
            except BackendError:
                b.breaker.record_success()  # it answered; the request itself was bad
                self.metrics.backend_calls.labels(b.id, "client_error").inc()
                raise
            except (httpx.TransportError, asyncio.TimeoutError, _Retryable) as e:
                b.breaker.record_failure()
                self.metrics.backend_calls.labels(b.id, "failure").inc()
                status = getattr(e, "status", 502)
                last = BackendError(status, f"{b.id}: {getattr(e, 'detail', None) or type(e).__name__}")
                failed.append(b.id)
            else:
                b.breaker.record_success()
                self.metrics.backend_calls.labels(b.id, "ok").inc()
                return result, b.id, failed
            if attempt == self.retries:
                break
            delay = random.uniform(0, min(self.backoff_max, self.backoff_base * 2**attempt))
            if time.monotonic() + delay >= deadline:
                break
            await asyncio.sleep(delay)
        raise last or BackendError(503, "model backends unavailable")

    async def complete(self, body: dict, rid: str) -> tuple[dict, str, list[str]]:
        async def op(b: Backend) -> dict:
            r = await self.http.post(
                f"{b.url}/v1/chat/completions", json=body, headers={"x-request-id": rid}, timeout=self.timeout
            )
            if r.status_code in RETRYABLE_STATUS:
                raise _Retryable(r.status_code, r.text[:200])
            if r.status_code >= 400:
                raise BackendError(r.status_code, r.text[:500])
            return r.json()

        return await self._with_failover(op, rid)

    async def open_stream(self, body: dict, rid: str) -> tuple[Upstream, str, list[str]]:
        async def op(b: Backend) -> Upstream:
            req = self.http.build_request(
                "POST", f"{b.url}/v1/chat/completions", json=body, headers={"x-request-id": rid}, timeout=self.timeout
            )
            resp = await self.http.send(req, stream=True)
            if resp.status_code != 200:
                text = (await resp.aread())[:500].decode(errors="replace")
                await resp.aclose()
                if resp.status_code in RETRYABLE_STATUS:
                    raise _Retryable(resp.status_code, text)
                raise BackendError(resp.status_code, text)
            it = resp.aiter_raw()
            try:
                first = await asyncio.wait_for(it.__anext__(), self.first_byte_timeout)
            except StopAsyncIteration:
                first = b""
            except BaseException:
                await resp.aclose()
                raise
            return Upstream(resp, it, first)

        return await self._with_failover(op, rid)
