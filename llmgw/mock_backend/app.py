"""A fake OpenAI-compatible model server for development and benchmarks.

Latency model: a fixed "prefill" delay plus a delay per generated token. A
semaphore stands in for the limited number of requests a GPU server can batch
at once, so overloading it causes queueing, like a real one.

The answer repeats the question ("Answer to: <question> || t0 t1 ..."). That
lets benchmarks check whether a cached answer really belonged to the question
that was asked.

Runtime knobs (POST /admin/config) let experiments break it on purpose:
failure_rate=1.0 makes every call fail with 503.
"""
from __future__ import annotations

import asyncio
import random
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..gateway.keys import message_text


def create_app(cfg: dict, backend_id: str) -> FastAPI:
    knobs = dict(cfg["mock_backend"])
    state = {"calls": 0, "failures": 0, "inflight": 0, "max_inflight": 0}
    sem_box = {"sem": asyncio.Semaphore(int(knobs["max_concurrency"]))}
    app = FastAPI(title=f"mock backend {backend_id}")

    def prefill_s() -> float:
        j = float(knobs["jitter_ms"])
        return max(0.0, float(knobs["base_latency_ms"]) + random.uniform(-j, j)) / 1000

    def answer_words(question: str, n_tokens: int) -> list[str]:
        return f"Answer to: {question} ||".split(" ") + [f"t{i}" for i in range(n_tokens)]

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        state["calls"] += 1
        if random.random() < float(knobs["failure_rate"]):
            state["failures"] += 1
            return JSONResponse({"error": {"message": f"{backend_id}: injected failure"}}, status_code=503)
        msgs = body.get("messages") or []
        question = message_text(msgs[-1]) if msgs else ""
        n_tokens = int(min(body.get("max_tokens") or knobs["answer_tokens"], knobs["answer_tokens"]))
        words = answer_words(question, n_tokens)
        model = body.get("model") or "mock-model"
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        per_token = float(knobs["per_token_ms"]) / 1000

        if body.get("stream"):
            async def gen():
                async with sem_box["sem"]:
                    state["inflight"] += 1
                    state["max_inflight"] = max(state["max_inflight"], state["inflight"])
                    try:
                        await asyncio.sleep(prefill_s())
                        head = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model}
                        yield _sse({**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
                        for i, w in enumerate(words):
                            await asyncio.sleep(per_token)
                            piece = w if i == 0 else " " + w
                            yield _sse({**head, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
                        yield _sse({**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                        yield b"data: [DONE]\n\n"
                    finally:
                        state["inflight"] -= 1

            return StreamingResponse(gen(), media_type="text/event-stream", headers={"x-backend-id": backend_id})

        async with sem_box["sem"]:
            state["inflight"] += 1
            state["max_inflight"] = max(state["max_inflight"], state["inflight"])
            try:
                await asyncio.sleep(prefill_s() + per_token * len(words))
            finally:
                state["inflight"] -= 1
        prompt_tokens = sum(len(message_text(m).split()) for m in msgs)
        return JSONResponse(
            {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": " ".join(words)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(words),
                          "total_tokens": prompt_tokens + len(words)},
            },
            headers={"x-backend-id": backend_id},
        )

    @app.get("/health")
    async def health():
        return {"ok": True, "backend": backend_id}

    @app.get("/stats")
    async def stats():
        return {"backend": backend_id, **state, "knobs": knobs}

    @app.post("/admin/config")
    async def configure(request: Request):
        changes = await request.json()
        knobs.update(changes)
        if "max_concurrency" in changes:
            sem_box["sem"] = asyncio.Semaphore(int(knobs["max_concurrency"]))
        return {"ok": True, "knobs": knobs}

    @app.post("/admin/reset")
    async def reset():
        state.update(calls=0, failures=0, max_inflight=state["inflight"])
        return {"ok": True}

    return app


def _sse(obj: dict) -> bytes:
    import json

    return b"data: " + json.dumps(obj).encode() + b"\n\n"
