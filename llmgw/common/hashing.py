"""Stable hashing helpers.

Python's built-in hash() is randomized per process, so two gateway processes
would place the same key on different cache nodes. Everything that must agree
across processes (ring positions, namespaces, cache keys, embedding buckets)
goes through blake2b instead.
"""
from __future__ import annotations

import hashlib


def h64(s: str) -> int:
    """64-bit integer hash, identical in every process and on every machine."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


def hex_digest(s: str, nbytes: int = 8) -> str:
    """Short hex digest used for namespaces and exact-match keys."""
    return hashlib.blake2b(s.encode(), digest_size=nbytes).hexdigest()
