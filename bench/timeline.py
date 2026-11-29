"""Cache-node crash, second by second: what a restarted node costs, with and without its WAL.

    python -m bench.timeline            # durability off, then on; writes results/timeline_cache_crash_wal.json

Scenario (the same load as exp_failures' cache-node drill): 30 req/s for 45 s
of Zipf-popular questions. cache-b is SIGKILLed at 15 s and restarted at 30 s.

* Durability off: cache-b comes back empty. Its namespaces miss on the primary,
  hit on the replica, and the gateways copy entries back (read repair).
* Durability on: cache-b replays its write-ahead log before it reports healthy,
  so it comes back with what it had at the moment of the kill.

SIGKILL, not SIGTERM: a clean shutdown would checkpoint first. This tests the
crash path, where everything comes from the log.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench import loadgen  # noqa: E402
from bench.experiments import RESULTS, cluster_with, gateway_counter, phase_stats  # noqa: E402
from bench.workload import make_workload  # noqa: E402

KILL_AT, RESTART_AT, RATE, DURATION = 15.0, 30.0, 30, 45


def per_second(records: list[dict]) -> list[dict]:
    out = []
    for s in range(DURATION):
        rs = [r for r in records if s <= r["t"] < s + 1]
        ok = [r for r in rs if r.get("status") == 200]
        served = [r for r in ok if (r.get("cache") or "").startswith("hit") or r.get("cache") == "coalesced"]
        out.append({"second": s, "requests": len(rs), "errors": len(rs) - len(ok),
                    "served_from_cache": round(len(served) / max(1, len(ok)), 3),
                    "p50_ms": round(loadgen.pct([r["latency_ms"] for r in ok], 50), 1) if ok else None})
    return out


def run(name: str, overrides: dict | None = None) -> dict:
    work = make_workload(RATE * DURATION, seed=11)
    with cluster_with(name, overrides) as c:
        node = next(n for n in c.cfg["cache_nodes"] if n["id"] == "cache-b")
        marks: dict = {}

        def restart():
            c.start("cache-b")  # returns once /health is green, i.e. after any WAL replay
            marks["repairs_at_restart"] = gateway_counter(c, "llmgw_read_repairs_total")
            marks["cache_b_after_restart"] = httpx.get(f"{node['url']}/stats", timeout=5).json()

        def kill():
            marks["cache_b_before_kill"] = httpx.get(f"{node['url']}/stats", timeout=5).json()["entries"]
            c.kill("cache-b")

        events = [(KILL_AT, kill), (RESTART_AT, restart)]
        recs = asyncio.run(loadgen.run(c.gateway_urls(), work, rate=RATE, events=events))
        repairs_total = gateway_counter(c, "llmgw_read_repairs_total")
        after = marks.get("cache_b_after_restart", {})
        dur = after.get("durability", {})
        return {
            "before (5-15 s)": phase_stats(recs, 5, KILL_AT),
            "during (15-30 s)": phase_stats(recs, KILL_AT, RESTART_AT),
            "after (30-45 s)": phase_stats(recs, RESTART_AT, 60),
            "total_errors": sum(r.get("status") != 200 for r in recs),
            "read_repairs_total": repairs_total,
            "read_repairs_after_restart": repairs_total - marks.get("repairs_at_restart", 0.0),
            "cache_b_entries_before_kill": marks.get("cache_b_before_kill"),
            "cache_b_entries_at_restart": after.get("entries"),
            "cache_b_recovery": dur.get("recovery"),
            "per_second": per_second(recs),
        }


def main() -> dict:
    out = {}
    for label, overrides in [("durability off", {}),
                             ("durability on", {"cache_node": {"durability": {"enabled": True}}})]:
        res = out[label] = run("timeline-" + label.split()[-1], overrides)
        a = res["after (30-45 s)"]
        print(f"  {label}: cache-b back with {res['cache_b_entries_at_restart']} entries "
              f"(had {res['cache_b_entries_before_kill']}), {res['read_repairs_after_restart']:.0f} read repairs after "
              f"restart, served from cache 30-45 s: {a['served_from_cache']:.1%}, errors {res['total_errors']}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "timeline_cache_crash_wal.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
