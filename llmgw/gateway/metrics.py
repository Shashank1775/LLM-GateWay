"""Prometheus metrics (GET /metrics) plus a JSON line per request.

Each gateway has its own registry and log file. The benchmark scripts read the
JSONL logs. A Prometheus server would scrape /metrics on every gateway.
"""
from __future__ import annotations

import json
import os
import threading

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)


class Metrics:
    def __init__(self, gateway_id: str, log_dir: str | None):
        self.gateway_id = gateway_id
        r = self.registry = CollectorRegistry()
        self.requests = Counter("llmgw_requests_total", "Requests by outcome", ["outcome", "status"], registry=r)
        self.latency = Histogram("llmgw_request_seconds", "End-to-end latency", ["outcome"], buckets=LATENCY_BUCKETS, registry=r)
        self.backend_calls = Counter("llmgw_backend_calls_total", "Model backend attempts", ["backend", "result"], registry=r)
        self.cache_node_errors = Counter("llmgw_cache_node_errors_total", "Failed calls to cache nodes", ["node"], registry=r)
        self.read_repairs = Counter("llmgw_read_repairs_total", "Entries copied back to a primary", registry=r)
        self.membership = Counter("llmgw_membership_events_total", "Cache nodes marked up/down", ["node", "event"], registry=r)
        self.ring_nodes = Gauge("llmgw_ring_nodes", "Cache nodes currently in the ring", registry=r)
        self.limiter_fallback = Counter("llmgw_ratelimit_fallback_total", "Rate-limit decisions made without Redis", registry=r)
        self._lock = threading.Lock()
        self._log = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self._log = open(os.path.join(log_dir, f"{gateway_id}.jsonl"), "a", buffering=1)

    def observe(self, rec: dict) -> None:
        outcome = rec.get("outcome", "unknown")
        self.requests.labels(outcome, str(rec.get("status", 0))).inc()
        if "latency_ms" in rec:
            self.latency.labels(outcome).observe(rec["latency_ms"] / 1000.0)
        if self._log:
            with self._lock:
                self._log.write(json.dumps(rec) + "\n")

    def render(self) -> bytes:
        return generate_latest(self.registry)

    def close(self) -> None:
        if self._log:
            self._log.close()
