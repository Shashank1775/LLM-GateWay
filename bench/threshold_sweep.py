"""Choose the semantic similarity threshold with data instead of guessing.

For labeled question pairs (duplicate or not), compute cosine similarity and,
for each threshold, the precision (of the pairs we'd treat as "same question",
how many really are) and the recall (of the real duplicates, how many we catch).
A wrong cache hit means a user gets someone else's answer, so pick the lowest
threshold that keeps precision above your target.

    # no downloads: synthetic pairs + hashing embedder
    python -m bench.threshold_sweep --pairs synthetic --embedder hashing

    # the real thing (needs requirements-ml.txt): Quora Question Pairs + MiniLM
    python -m bench.threshold_sweep --pairs qqp --embedder sentence-transformers --n 5000
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np

from llmgw.gateway.embeddings import HashingEmbedder
from llmgw.gateway.keys import normalize_text, number_guard


def load_pairs(source: str, n: int) -> list[tuple[str, str, int]]:
    if source == "synthetic":
        from .workload import labeled_pairs

        return [(a, b, y) for a, b, y, _ in labeled_pairs(n)]
    from datasets import load_dataset  # requirements-ml.txt

    ds = load_dataset("nyu-mll/glue", "qqp", split="validation")
    idx = random.Random(0).sample(range(len(ds)), min(n, len(ds)))
    return [(ds[i]["question1"], ds[i]["question2"], int(ds[i]["label"])) for i in idx]


def embed_all(texts: list[str], embedder: str, model: str) -> np.ndarray:
    texts = [normalize_text(t) for t in texts]
    if embedder == "hashing":
        e = HashingEmbedder(512)
        return np.stack([e.embed(t) for t in texts])
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model)
    return m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)


def sweep(pairs, embedder="hashing", model="all-MiniLM-L6-v2", guard=True, target=0.98):
    a = embed_all([p[0] for p in pairs], embedder, model)
    b = embed_all([p[1] for p in pairs], embedder, model)
    sims = (a * b).sum(axis=1)
    labels = np.array([p[2] for p in pairs])
    same_numbers = np.array([number_guard(normalize_text(p[0])) == number_guard(normalize_text(p[1])) for p in pairs])
    rows = []
    for t in np.arange(0.70, 0.995, 0.02):
        pred = sims >= t
        if guard:
            pred &= same_numbers
        tp = int((pred & (labels == 1)).sum())
        fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"threshold": round(float(t), 2), "precision": round(precision, 4), "recall": round(recall, 4),
                     "false_hits": fp})
    ok = [r for r in rows if r["precision"] >= target]
    best = min(ok, key=lambda r: r["threshold"]) if ok else None
    return rows, best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", choices=["synthetic", "qqp"], default="synthetic")
    ap.add_argument("--embedder", choices=["hashing", "sentence-transformers"], default="hashing")
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--target-precision", type=float, default=0.98)
    ap.add_argument("--no-guard", action="store_true")
    args = ap.parse_args()
    pairs = load_pairs(args.pairs, args.n)
    rows, best = sweep(pairs, args.embedder, args.model, not args.no_guard, args.target_precision)
    print(f"{len(pairs)} pairs, {sum(p[2] for p in pairs)} true duplicates, embedder={args.embedder}")
    print(f"{'threshold':>9} {'precision':>9} {'recall':>7} {'false hits':>10}")
    for r in rows:
        print(f"{r['threshold']:>9.2f} {r['precision']:>9.3f} {r['recall']:>7.3f} {r['false_hits']:>10d}")
    print("recommended:", json.dumps(best))


if __name__ == "__main__":
    main()
