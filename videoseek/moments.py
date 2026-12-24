"""A bounded joint document/moment pool that uses exactly the same features as training."""

import time
from functools import lru_cache

import numpy as np

from localization.selector_index import (
    ARTIFACT,
    FILES,
    PER_FILE,
    dual_index,
    fused_scores,
)
from videoseek.catalog import benchmark
from videoseek.features import encode_text
from videoseek.video import search


@lru_cache(maxsize=1)
def report_index():
    b = benchmark()
    return dual_index({key: b.read(key) for key in b.positions}, b.catalog)


def make_pool(engine, lib, revision, scope, query, *, vector=None):
    started = time.perf_counter()
    localizer, param = engine.runtime()
    selected = ARTIFACT.is_file() and localizer is not None
    if selected:
        from localization.selector import describe, rank, restore

        net, centroid = restore()
    else:
        net, centroid = None, np.zeros(512, np.float32)
    if scope == "local":
        index = engine.moment_index(revision)
        read = engine.matrix
    else:
        index = report_index()
        read = benchmark().read
    ready = time.perf_counter()
    text = encode_text([query])[0] if vector is None else vector
    encoded = time.perf_counter()
    sim = fused_scores(index, text, centroid)
    top = np.argsort(-sim, kind="stable")[:FILES]
    recalled = time.perf_counter()
    hits, desc = [], []
    for file_rank, i in enumerate(top, 1):
        key = index[0].ids[i]
        matrix = read(key)
        duration = lib[key]["duration"] if lib else len(matrix) * 2
        obj = search(matrix, query, localizer, param, duration, text=text)
        spans = obj["spans"][:PER_FILE]
        if selected:
            desc.extend(
                describe(matrix, text, centroid, sim[i], spans, obj["relevance"])
            )
        for j, (a, b, s) in enumerate(spans, 1):
            hits.append(
                {
                    "id": key,
                    "name": lib[key]["name"] if lib else key,
                    "span": [a, b],
                    "duration": duration,
                    "file_rank": file_rank,
                    "moment_rank": j,
                    "retrieval": round(float(sim[i]), 6),
                    "location": s,
                }
            )
    located = time.perf_counter()
    if selected:
        scores, _ = rank(net, desc)
        for row, score in zip(hits, scores, strict=True):
            row["rank_score"] = round(float(score), 6)
        hits = [hits[i] for i in np.argsort(-scores, kind="stable")]
    else:
        # Untrained baseline favors distinct sources at a budget of two.
        hits.sort(key=lambda row: row["moment_rank"])
    ranked = time.perf_counter()
    stamps = [started, ready, encoded, recalled, located, ranked]
    names = ("prepare", "text", "recall", "locate", "rank")
    timings = {
        k: round((b - a) * 1000, 3) for k, a, b in zip(names, stamps, stamps[1:])
    }
    return {
        "scope": scope,
        "query": query,
        "searched": len(sim),
        "hits": hits,
        "compute_ms": timings,
        "ranker": net.kind if selected else "distinct_sources",
        "localizer": "joint-42" if localizer is not None else "adaptive",
        "index_bytes": sum(cat.vectors.nbytes for cat in index),
    }
