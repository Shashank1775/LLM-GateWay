"""Turning a question into a vector for the semantic cache.

Two providers:
* sentence-transformers (all-MiniLM-L6-v2, 384 dims): a real semantic model.
  Use it for real runs and any numbers you report.
* hashing: words + character trigrams + word pairs hashed into a fixed-size
  vector. No download and no GPU. It catches rewordings that share words, and
  it is what the tests use. It does not understand synonyms.

Vectors are L2-normalized, so cosine similarity is just a dot product.
"""
from __future__ import annotations

import hashlib
import re
from collections import OrderedDict

import numpy as np

_WORD = re.compile(r"[a-z0-9#+]+")


class HashingEmbedder:
    name = "hashing"
    heavy = False  # cheap enough to run on the event loop

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str):
        words = _WORD.findall(text.lower())
        for w in words:
            yield w, 1.0
            padded = f"<{w}>"
            for i in range(len(padded) - 2):
                yield padded[i : i + 3], 0.5
        for a, b in zip(words, words[1:]):
            yield f"{a}_{b}", 0.7

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
            # The sign bit keeps colliding features from always adding up.
            v[h % self.dim] += weight if (h >> 63) & 1 else -weight
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0 else v


class SentenceTransformerEmbedder:
    name = "sentence-transformers"
    heavy = True  # ~5-20 ms on CPU: run in a thread so the event loop stays free

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.name = f"st:{model_name}"

    def embed(self, text: str) -> np.ndarray:
        return self.model.encode(text, normalize_embeddings=True).astype(np.float32)


class CachedEmbedder:
    """Small LRU in front of the model: popular questions are embedded once."""

    def __init__(self, inner, size: int = 20_000):
        self.inner = inner
        self.size = size
        self.name = inner.name
        self.dim = inner.dim
        self.heavy = inner.heavy
        self._lru: OrderedDict[str, np.ndarray] = OrderedDict()

    def embed(self, text: str) -> np.ndarray:
        v = self._lru.get(text)
        if v is not None:
            self._lru.move_to_end(text)
            return v
        v = self.inner.embed(text)
        v.setflags(write=False)
        self._lru[text] = v
        if len(self._lru) > self.size:
            self._lru.popitem(last=False)
        return v


def make_embedder(cfg: dict) -> CachedEmbedder:
    provider = cfg.get("provider", "hashing")
    if provider == "hashing":
        inner = HashingEmbedder(int(cfg.get("dim", 512)))
    elif provider == "sentence-transformers":
        inner = SentenceTransformerEmbedder(cfg.get("model", "all-MiniLM-L6-v2"))
    else:
        raise ValueError(f"unknown embeddings provider {provider!r}")
    return CachedEmbedder(inner)
