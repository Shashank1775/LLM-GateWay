"""Run the whole cluster on one machine as separate processes (no Docker needed).

    python scripts/cluster.py up [--config config.yaml] [--gateways 3]
    python scripts/cluster.py status
    python scripts/cluster.py kill cache-b     # SIGKILL: a crash, not a clean shutdown
    python scripts/cluster.py start cache-b
    python scripts/cluster.py down

Each service is its own OS process with its own port. A killed node really
disappears: open connections break and its memory is gone, the same failures
the system has to survive in production.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llmgw import config as C  # noqa: E402


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            return stat.read_text().split(") ")[1][0] != "Z"  # zombie = already dead
        except (OSError, IndexError):
            return True
    return True


class Cluster:
    def __init__(self, config_path: str = "config.yaml", workdir: str | Path | None = None):
        self.config_path = str(Path(config_path).resolve())
        self.cfg = C.load(self.config_path)
        self.workdir = Path(workdir) if workdir else ROOT / ".cluster"
        self.logs = self.workdir / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.state_file = self.workdir / "state.json"
        self.state: dict[str, int] = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.procs: dict[str, subprocess.Popen] = {}

    # ---- process table -------------------------------------------------------
    def specs(self) -> dict[str, tuple[list[str], str]]:
        py, cp = sys.executable, self.config_path
        port = urlparse(self.cfg["redis"]["url"]).port or 6379
        out: dict[str, tuple[list[str], str]] = {
            "redis": (["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
                       "--bind", "127.0.0.1"], f"redis:{port}")
        }
        for n in self.cfg["cache_nodes"]:
            out[n["id"]] = ([py, "-m", "llmgw.cache_node", "--config", cp, "--id", n["id"]], n["url"] + "/health")
        for n in self.cfg["backends"]:
            out[n["id"]] = ([py, "-m", "llmgw.mock_backend", "--config", cp, "--id", n["id"]], n["url"] + "/health")
        for n in self.cfg["gateways"]:
            out[n["id"]] = ([py, "-m", "llmgw.gateway", "--config", cp, "--id", n["id"]], n["url"] + "/health")
        return out

    def _save(self) -> None:
        self.state_file.write_text(json.dumps(self.state, indent=2))

    def alive(self, name: str) -> bool:
        p = self.procs.get(name)
        if p is not None:
            return p.poll() is None
        pid = self.state.get(name)
        return bool(pid) and _pid_alive(pid)

    # ---- control -------------------------------------------------------------
    def start(self, name: str, wait: bool = True) -> None:
        if self.alive(name):
            return
        cmd, health = self.specs()[name]
        log = open(self.logs / f"{name}.log", "a")
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        self.procs[name] = p
        self.state[name] = p.pid
        self._save()
        if wait:
            self.wait_healthy(name)

    def wait_healthy(self, name: str, timeout: float = 30.0) -> None:
        _, health = self.specs()[name]
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.alive(name):
                raise RuntimeError(f"{name} exited; see {self.logs / (name + '.log')}")
            try:
                if health.startswith("redis:"):
                    import redis

                    if redis.Redis(port=int(health.split(":")[1]), socket_timeout=0.5).ping():
                        return
                elif httpx.get(health, timeout=0.5).status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.1)
        raise RuntimeError(f"{name} did not become healthy within {timeout}s")

    def kill(self, name: str, sig: int = signal.SIGKILL) -> None:
        pid = self.state.pop(name, None)
        self._save()
        p = self.procs.pop(name, None)
        if pid and _pid_alive(pid):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if p is not None:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

    def restart(self, name: str) -> None:
        self.kill(name)
        self.start(name)

    def up(self, gateways: int | None = None) -> None:
        self.down()
        self.start("redis")
        for n in self.cfg["cache_nodes"]:
            self.start(n["id"], wait=False)
        for n in self.cfg["backends"]:
            self.start(n["id"], wait=False)
        for n in self.cfg["cache_nodes"] + self.cfg["backends"]:
            self.wait_healthy(n["id"])
        for n in self.cfg["gateways"][: gateways or len(self.cfg["gateways"])]:
            self.start(n["id"], wait=False)
        for n in self.cfg["gateways"][: gateways or len(self.cfg["gateways"])]:
            self.wait_healthy(n["id"])
        time.sleep(0.5)  # let gateways finish their first health-check round

    def down(self) -> None:
        for name in list(self.state):
            self.kill(name, signal.SIGTERM if name != "redis" else signal.SIGKILL)

    def gateway_urls(self, count: int | None = None) -> list[str]:
        gws = self.cfg["gateways"][: count or len(self.cfg["gateways"])]
        return [g["url"] for g in gws]

    def status(self) -> dict[str, bool]:
        return {name: self.alive(name) for name in self.specs()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["up", "down", "status", "kill", "start", "restart"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--gateways", type=int)
    args = ap.parse_args()
    c = Cluster(args.config)
    if args.command == "up":
        c.up(args.gateways)
        print("cluster up. gateways:", ", ".join(c.gateway_urls(args.gateways)))
    elif args.command == "down":
        c.down()
        print("cluster down")
    elif args.command == "status":
        for name, ok in c.status().items():
            print(f"{name:12s} {'running' if ok else '-'}")
    else:
        if not args.name:
            raise SystemExit(f"{args.command} needs a node name")
        getattr(c, args.command)(args.name)
        print(f"{args.command} {args.name}: done")


if __name__ == "__main__":
    main()
