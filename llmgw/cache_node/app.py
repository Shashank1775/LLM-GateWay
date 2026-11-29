"""Cache node HTTP API.

POST /lookup   {namespace, exact_key?, vector?, threshold?, include_entry?}
POST /put      {namespace, exact_key, query, vector?, response, ttl_s}
GET  /health   used by every gateway's failure detector
GET  /stats
POST /admin/flush

With cache_node.durability.enabled, the node replays its write-ahead log
(durable.py) before it starts serving, so /health only turns green once the
recovered entries are back in memory.

A cache node knows nothing about the ring or the other nodes. Placement,
replication and repair are the gateways' job, which keeps nodes simple and
interchangeable.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..common import vectors
from .store import Store


def create_app(cfg: dict, node_id: str) -> FastAPI:
    ncfg = cfg["cache_node"]
    store = Store(max_entries=int(ncfg["max_entries"]))
    journal = None
    dcfg = ncfg.get("durability") or {}
    if dcfg.get("enabled"):
        from .durable import Journal

        # Recover here, before the app exists: uvicorn can't accept a request
        # until create_app returns, so nobody sees a half-loaded node.
        journal = Journal(Path(dcfg["dir"]) / node_id, sync=dcfg.get("sync", "interval"),
                          sync_interval_ms=dcfg.get("sync_interval_ms", 10),
                          checkpoint_mb=dcfg.get("checkpoint_mb", 64))
        info = journal.recover(store)
        logging.getLogger("llmgw.cache_node").info("%s recovered %s", node_id, info)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async def sweeper():
            while True:
                await asyncio.sleep(float(ncfg["sweep_interval_s"]))
                store.sweep()

        task = asyncio.create_task(sweeper())
        try:
            yield
        finally:
            task.cancel()
            if journal is not None:
                journal.close()  # clean shutdown (SIGTERM): checkpoint + fsync

    app = FastAPI(title=f"cache node {node_id}", lifespan=lifespan)
    app.state.store = store

    @app.post("/lookup")
    async def lookup(request: Request):
        p = await request.json()
        vec = vectors.decode(p["vector"]) if p.get("vector") else None
        e, kind, score = store.lookup(p["namespace"], p.get("exact_key"), vec, p.get("threshold"), p.get("guard"))
        if e is None:
            return JSONResponse({"hit": False})
        out = {"hit": True, "kind": kind, "similarity": score, "response": e.response}
        if p.get("include_entry"):  # the gateway wants to copy this entry to a primary that missed
            out["entry"] = {
                "exact_key": e.exact_key,
                "query": e.query,
                "guard": e.guard,
                "vector": vectors.encode(e.vector) if e.vector is not None else None,
                "response": e.response,
                "ttl_s": max(1.0, e.expires_at - time.time()),
            }
        return JSONResponse(out)

    @app.post("/put")
    async def put(request: Request):
        p = await request.json()
        vec = vectors.decode(p["vector"]) if p.get("vector") else None
        store.put(p["namespace"], p["exact_key"], p.get("query", ""), vec, p["response"],
                  float(p.get("ttl_s", 3600)), p.get("guard", ""))
        return JSONResponse({"ok": True})

    @app.get("/health")
    async def health():
        return JSONResponse({"ok": True, "node": node_id, "entries": len(store)})

    @app.get("/stats")
    async def stats():
        durability = journal.stats() if journal is not None else {"enabled": False}
        return JSONResponse({"node": node_id, "entries": len(store), "namespaces": len(store.exact), **store.stats,
                             "durability": durability})

    @app.post("/admin/flush")
    async def flush():
        store.clear()
        if journal is not None:
            journal.checkpoint()  # an empty snapshot, so a restart doesn't bring the flushed entries back
        return JSONResponse({"ok": True})

    return app
