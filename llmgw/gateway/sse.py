"""Server-sent events (the OpenAI streaming format) in both directions.

* stream_from_completion: replay a cached answer as a stream, so a client that
  asked for stream=true can still be served from the cache.
* StreamCollector: watch a live stream pass through to the client and rebuild
  the full answer, so a streamed miss can still be cached afterwards.
"""
from __future__ import annotations

import json
import time

DONE = b"data: [DONE]\n\n"


def event(obj: dict) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def stream_from_completion(comp: dict, chunk_chars: int = 48):
    choice = comp["choices"][0]
    content = (choice.get("message") or {}).get("content") or ""
    base = {
        "id": comp.get("id"),
        "object": "chat.completion.chunk",
        "created": comp.get("created", int(time.time())),
        "model": comp.get("model"),
    }
    yield event({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
    for i in range(0, len(content), chunk_chars):
        piece = content[i : i + chunk_chars]
        yield event({**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
    yield event({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}]})
    yield DONE


class StreamCollector:
    def __init__(self):
        self._buf = b""
        self.parts: list[str] = []
        self.done = False
        self.finish_reason: str | None = None
        self.model: str | None = None
        self.usage: dict | None = None

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk.replace(b"\r\n", b"\n")
        while b"\n\n" in self._buf:
            raw, self._buf = self._buf.split(b"\n\n", 1)
            for line in raw.split(b"\n"):
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    self.done = True
                    continue
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                self.model = obj.get("model") or self.model
                if obj.get("usage"):
                    self.usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        self.parts.append(delta["content"])
                    if ch.get("finish_reason"):
                        self.finish_reason = ch["finish_reason"]

    def completion(self, rid: str, model: str | None) -> dict:
        out = {
            "id": f"chatcmpl-{rid}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model or model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(self.parts)},
                    "finish_reason": self.finish_reason or "stop",
                }
            ],
        }
        if self.usage:
            out["usage"] = self.usage
        return out
