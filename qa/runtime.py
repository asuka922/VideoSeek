"""Multiple-choice diagnostic. Does not change the free-answer agent's responses."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from videoseek.features import unit
from videoseek.retrieval import Busy
from videoseek.video_agent import SLOTS

from .motion import frame_vectors, inspect, sample
from .review import review
from .risk import decide
from .signals import NAMES, encode_phrases, make, phrases
from .vision import frame_strip, predict


def verifier():
    model = json.loads(Path("models/qa-verifier.json").read_bytes())
    if model["features"] != NAMES:
        raise ValueError("纠错模型和特征不匹配")
    return np.array(model["selected"]["coef"])


def corrected(q, opts, vectors, vec, flow, first, second, coef):
    x = make(q, opts, vec, flow, first, second, vectors)
    scores = x @ coef
    return {"pick": int(scores.argmax()), "scores": scores.round(5).tolist()}


def rank_bank(ids, matrix, q, opts, vectors, expand):
    # Every option gets the same weight; never use a label to form the retrieval key.
    query = vectors[q]
    if expand:
        avg = np.mean([vectors[q + " " + o] for o in opts], axis=0)
        query = unit((query + avg)[None])[0]
    sim = (matrix @ query).mean(1)
    return [ids[i] for i in np.argsort(-sim, kind="stable")]


def answer_file(path, q, opts, vectors=None, *, policy="always"):
    if vectors is None:
        vectors = encode_phrases(phrases(q, opts))
    image, frames = frame_strip(path)
    first = predict(image, q, opts)
    vec, flow, ts, grid = inspect(path)
    risk = None
    if policy == "risk":
        risk, needs_review = decide(q, opts, vectors, vec, flow, first)
        if not needs_review:
            return {
                "risk": risk,
                "vlm_calls": 1,
                "base": first["pick"],
                "dense": None,
                "selected": first["pick"],
                "scores": None,
                "frames": frames,
                "review": [],
            }
    dense = review(grid, q, opts)
    out = corrected(q, opts, vectors, vec, flow, first, dense, verifier())
    return {
        "risk": risk,
        "vlm_calls": 2,
        "base": first["pick"],
        "dense": dense["pick"],
        "selected": out["pick"],
        "scores": out["scores"],
        "frames": frames,
        "review": ts.round(2).tolist(),
    }


@lru_cache(maxsize=256)
def local_frames(path, mtime, size):
    # Size and mtime invalidate cached features if the file is replaced in place.
    return frame_vectors(sample(path)[0])


def quiz(engine, key, q, opts, policy="always"):
    if not SLOTS.acquire(blocking=False):
        raise Busy()
    try:
        vectors = encode_phrases(phrases(q, opts))
        routes = None
        if key == "library":
            lib = engine.jobs.library()
            if not lib:
                raise ValueError("请先导入视频")
            ids = sorted(lib)
            mats = []
            for k in ids:
                path = Path(lib[k]["file"])
                stat = path.stat()
                mats.append(local_frames(path, stat.st_mtime_ns, stat.st_size))
            matrix = np.stack(mats)
            original = rank_bank(ids, matrix, q, opts, vectors, False)[0]
            key = rank_bank(ids, matrix, q, opts, vectors, True)[0]
            routes = {
                "n": len(ids),
                "stem": lib[original]["name"],
                "expanded": lib[key]["name"],
            }
        entry = engine.jobs.entry(key)
        if not entry:
            raise KeyError(key)
        return {
            "video_id": key,
            "video_name": entry["name"],
            "routes": routes,
            **answer_file(entry["file"], q, opts, vectors, policy=policy),
        }
    finally:
        SLOTS.release()
