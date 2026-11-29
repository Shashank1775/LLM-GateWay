"""Configuration: one YAML file describes the whole cluster.

Every process (gateway, cache node, mock backend) reads the same file and finds
its own entry by id, so the topology lives in exactly one place.
"""
from __future__ import annotations

import copy
from urllib.parse import urlparse

import yaml

DEFAULTS: dict = {
    # Bump this to invalidate every cached answer at once (it is part of every
    # namespace, so old entries simply stop matching and age out).
    "cache_version": "v1",
    # 127.0.0.1 for the local cluster; 0.0.0.0 inside Docker.
    "bind_host": "127.0.0.1",
    "redis": {"url": "redis://127.0.0.1:6390/0", "timeout_s": 0.5},
    "embeddings": {
        # "hashing" needs no download (good for tests); "sentence-transformers"
        # is the real semantic model.
        "provider": "hashing",
        "model": "all-MiniLM-L6-v2",
        "dim": 512,
    },
    "gateway": {
        "api_keys": {"sk-demo": "demo"},
        "cache": {
            "enabled": True,
            "exact": True,
            "semantic": True,
            "similarity_threshold": 0.9,
            # OpenAI's default temperature is 1.0, so 1.0 means "cache unless
            # the client explicitly asks for extra randomness".
            "max_cacheable_temperature": 1.0,
            "ttl_s": 3600,
            # "background": answer the client first, write to the cache after.
            # "inline": finish the cache writes before answering
            # (read-your-writes, slightly slower misses).
            "write_mode": "background",
            "request_timeout_s": 0.5,
        },
        "ring": {"virtual_nodes": 128, "replication_factor": 2, "read_repair": True},
        "membership": {"health_interval_s": 1.0, "fail_after": 2, "rise_after": 2},
        "rate_limit": {
            "mode": "redis",            # redis | local_sync | off
            "requests_per_s": 1000,     # per API key, across ALL gateways
            "burst": 2000,
            "sync_interval_s": 0.25,    # local_sync only
            "on_redis_failure": "local_share",  # local_share | allow | deny
        },
        "coalescing": {"enabled": True, "lease_ms": 3000, "poll_ms": 20, "result_ttl_ms": 15000},
        "redis_guard": {"failure_threshold": 1, "cooldown_s": 1.0},
        "backends": {
            "retries": 2,
            "backoff_base_ms": 50,
            "backoff_max_ms": 1000,
            "connect_timeout_s": 1.0,
            "first_byte_timeout_s": 30.0,
            "attempt_timeout_s": 60.0,
            "deadline_s": 90.0,
            "breaker": {"failure_threshold": 5, "cooldown_s": 5.0},
        },
        "log_dir": ".cluster/logs",
    },
    "cache_node": {
        "max_entries": 200_000,
        "sweep_interval_s": 30,
        # Write-ahead log + snapshots (C++, native/walstore) so a restarted node
        # comes back with its entries instead of empty. Needs
        # `python scripts/build_native.py walstore`. Files: <dir>/<node id>/.
        "durability": {
            "enabled": False,
            "dir": ".cluster/data",
            "sync": "interval",       # always | interval | none (only matters for power loss)
            "sync_interval_ms": 10,
            "checkpoint_mb": 64,      # snapshot + fresh log once the log passes this
        },
    },
    # The Go edge proxy (edge/, built to bin/edge): one front-door address that
    # sends every copy of a question to the same gateway. Off unless the config
    # turns it on, so anything that doesn't ask for it runs exactly as before.
    "edge": {
        "enabled": False,
        "listen": "127.0.0.1:8000",
        "policy": "hash",            # hash | round_robin | least_conn
        "retries": 2,                # extra gateways to try when one gives no response
        "vnodes": 64,
        "health_interval_ms": 500,
        "fail_after": 2,
        "rise_after": 2,
    },
    "mock_backend": {
        "base_latency_ms": 300,
        "per_token_ms": 8,
        "jitter_ms": 50,
        "answer_tokens": 24,
        "failure_rate": 0.0,
        "max_concurrency": 64,
    },
    "gateways": [
        {"id": "gw-1", "url": "http://127.0.0.1:8001"},
        {"id": "gw-2", "url": "http://127.0.0.1:8002"},
        {"id": "gw-3", "url": "http://127.0.0.1:8003"},
    ],
    "cache_nodes": [
        {"id": "cache-a", "url": "http://127.0.0.1:7001"},
        {"id": "cache-b", "url": "http://127.0.0.1:7002"},
        {"id": "cache-c", "url": "http://127.0.0.1:7003"},
    ],
    "backends": [
        {"id": "primary", "url": "http://127.0.0.1:9001", "priority": 0},
        {"id": "fallback", "url": "http://127.0.0.1:9002", "priority": 1},
    ],
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path: str | None) -> dict:
    data = {}
    if path:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    return deep_merge(DEFAULTS, data)


def find(cfg: dict, section: str, node_id: str) -> dict:
    for entry in cfg[section]:
        if entry["id"] == node_id:
            return entry
    raise SystemExit(f"no {section} entry with id {node_id!r} in config")


def port_of(url: str) -> int:
    return urlparse(url).port or 80
