"""Shared NumPy retrieval for the CPU demo, trained ranker and offline evaluations."""

from pathlib import Path

import numpy as np

from videoseek.catalog import Catalog

ARTIFACT = Path("models/selector.pt")
FILES = 3
PER_FILE = 2


def centered(text, centroid):
    return text - 0.5 * centroid


def dual_index(bank, narrow=None):
    """10s preserves short events, 40s gives context, pooling uses the same 2s grid."""
    return (narrow or Catalog.build(bank, 5)), Catalog.build(bank, 20)


def similarities(catalog, text):
    dots = np.einsum("ij,j->i", catalog.vectors, text)
    return np.maximum.reduceat(dots, catalog.offsets)


def fused_scores(index, text, centroid):
    q = centered(text, centroid)
    a, b = index
    return (similarities(a, q) + similarities(b, q)) * 0.5
