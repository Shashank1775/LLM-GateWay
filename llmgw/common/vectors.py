"""Embedding vectors travel between gateways and cache nodes as base64-encoded
float32 bytes. That is about 4x smaller than a JSON list of floats and much
faster to parse."""
from __future__ import annotations

import base64

import numpy as np


def encode(v: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(v, dtype=np.float32).tobytes()).decode()


def decode(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32)
