"""Deciding what can be cached, and under which keys.

Two keys come out of every cacheable request:

* namespace: everything that must match before two questions may share an
  answer: tenant (API key owner), model, sampling params, the full conversation
  before the last message, the embedder, and the cache version. Namespaces are
  also the unit of sharding: a namespace lives on one primary + replica.
* exact_key: namespace + the normalized last user message.

Only the last user message is compared semantically. Everything else must match
exactly, so a cached answer is never reused across tenants, models, system
prompts or different conversation histories.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass

from ..common.hashing import hex_digest

_WS = re.compile(r"\s+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def normalize_text(s: str) -> str:
    """Case, Unicode form and whitespace don't change the meaning of a question,
    so they shouldn't stop an exact-match hit."""
    s = unicodedata.normalize("NFKC", s or "").strip().lower()
    return _WS.sub(" ", s)


def message_text(m: dict) -> str:
    c = m.get("content", "")
    if isinstance(c, list):  # OpenAI "content parts"
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def number_guard(text: str) -> str:
    """The numbers in a question, e.g. "5|10".

    Embeddings barely notice numbers: "convert 5 km to miles" and "convert 50 km
    to miles" come out nearly identical, but need different answers. A semantic
    hit is only accepted when both questions contain exactly the same numbers.
    """
    return "|".join(sorted(_NUM.findall(text)))


@dataclass(frozen=True)
class CacheKeys:
    namespace: str
    exact_key: str
    query_text: str  # normalized last user message: the text that gets embedded
    guard: str  # numbers that must match for a semantic hit


def cache_keys(tenant: str, body: dict, *, max_temperature: float, salt: str) -> CacheKeys | None:
    """Return the cache keys, or None if this request must not use the cache."""
    msgs = body.get("messages") or []
    if not msgs or msgs[-1].get("role") != "user":
        return None
    if body.get("tools") or body.get("functions") or (body.get("n") or 1) != 1:
        return None  # tool calls and multi-sample requests aren't safely reusable
    temperature = float(body.get("temperature", 1.0))  # OpenAI's default is 1.0
    if temperature > max_temperature:
        return None
    params = {
        "model": body.get("model"),
        "temperature": round(temperature, 2),
        "max_tokens": body.get("max_tokens") or body.get("max_completion_tokens"),
        "top_p": body.get("top_p"),
        "response_format": body.get("response_format"),
    }
    context = [
        {"role": m.get("role"), "content": normalize_text(message_text(m))} for m in msgs[:-1]
    ]
    ns_source = json.dumps(
        {"tenant": tenant, "params": params, "context": context, "salt": salt},
        sort_keys=True,
        separators=(",", ":"),
    )
    namespace = hex_digest(ns_source, 8)
    query = normalize_text(message_text(msgs[-1]))
    exact_key = hex_digest(namespace + "\x00" + query, 12)
    return CacheKeys(namespace, exact_key, query, number_guard(query))
