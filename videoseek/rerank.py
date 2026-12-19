"""Rerank a shortlist with multiscale similarity statistics, using only frozen CLIP embeddings."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path("models/catalog-ranker.json")
SHORTLIST = 10
WIDTHS = (1, 2, 4, 8, 16, 32, 64)


def features(matrix, text, coarse):
    # Stay local on long videos. Never use filenames, IDs, query IDs or annotations.
    sim = np.einsum("ij,j->i", matrix, text)
    prefix = np.concatenate(([0.0], np.cumsum(sim, dtype=np.float64)))
    peaks = []
    for width in WIDTHS:
        w = min(width, len(sim))
        peaks.append((prefix[w:] - prefix[:-w]).max() / w)
    return np.array([coarse, *peaks, sim.std(), sim.mean()], dtype=np.float64)


@lru_cache(maxsize=1)
def weights():
    w = json.loads(WEIGHTS.read_text())
    return np.asarray(w["coef"]), np.asarray(w["mean"]), np.asarray(w["std"])


def score(feats, params):
    coef, mean, std = params
    return ((np.asarray(feats) - mean) / std) @ coef


def shortlist(cat, text, read, k):
    pool = cat.candidates(text, max(k, SHORTLIST))
    if len(pool) < 2 or not WEIGHTS.exists():
        return [(item, None) for item in pool[:k]]
    x = [features(read(key), text, sim) for key, sim, _ in pool]
    ranks = score(x, weights())
    return [(pool[i], float(ranks[i])) for i in np.argsort(-ranks, kind="stable")[:k]]
