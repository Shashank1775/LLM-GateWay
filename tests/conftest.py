import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import redis
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.cluster import Cluster  # noqa: E402


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_redis(port: int) -> subprocess.Popen:
    p = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no", "--bind", "127.0.0.1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        try:
            if redis.Redis(port=port, socket_timeout=0.2).ping():
                return p
        except redis.exceptions.RedisError:
            time.sleep(0.05)
    raise RuntimeError("redis did not start")


@pytest.fixture(scope="session")
def redis_url():
    port = free_port()
    p = start_redis(port)
    yield f"redis://127.0.0.1:{port}/0"
    p.kill()
    p.wait()


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    d = tmp_path_factory.mktemp("cluster")
    url = lambda: f"http://127.0.0.1:{free_port()}"  # noqa: E731
    cfg = {
        "redis": {"url": f"redis://127.0.0.1:{free_port()}/0"},
        "embeddings": {"provider": "hashing", "dim": 512},
        "gateway": {
            "api_keys": {f"sk-t{i}": f"t{i}" for i in range(1, 10)},
            "cache": {"similarity_threshold": 0.85},
            "membership": {"health_interval_s": 0.3, "fail_after": 2, "rise_after": 2},
            "rate_limit": {"mode": "redis", "requests_per_s": 20, "burst": 50},
            "backends": {"breaker": {"failure_threshold": 3, "cooldown_s": 1.0}, "backoff_base_ms": 5},
            "log_dir": str(d / "logs"),
        },
        "mock_backend": {"base_latency_ms": 150, "per_token_ms": 1, "jitter_ms": 5, "answer_tokens": 8},
        "gateways": [{"id": f"gw-{i}", "url": url()} for i in (1, 2)],
        "cache_nodes": [{"id": f"cache-{n}", "url": url()} for n in "abc"],
        "backends": [
            {"id": "primary", "url": url(), "priority": 0},
            {"id": "fallback", "url": url(), "priority": 1},
        ],
    }
    path = d / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    c = Cluster(str(path), workdir=d)
    c.up()
    yield c
    c.down()
