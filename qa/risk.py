"""Estimate first-pass failure risk before making a second VLM call."""

import json
from pathlib import Path

import numpy as np

from .signals import NAMES, make

MODEL = Path("models/qa-risk.json")
COLUMNS = [i for i, name in enumerate(NAMES) if not name.startswith("second_")]
FEATURES = [NAMES[i] for i in COLUMNS] + ["uncertainty", "margin", "entropy"]


def features(q, opts, vectors, vec, flow, first):
    # The answer model is not run and no trajectory labels are accepted here.
    missing = {"pick": -1, "logits": [0.0] * len(opts)}
    x = make(q, opts, vec, flow, first, missing, vectors)[first["pick"], COLUMNS]
    lp = np.sort(np.asarray(first["logits"], dtype=float))
    prob = np.exp(lp - lp[-1])
    prob /= prob.sum()
    return np.r_[x, 1 - prob[-1], lp[-1] - lp[-2], -(prob * np.log(prob)).sum()]


def estimate(x, model):
    if model["features"] != FEATURES:
        raise ValueError("复查策略与特征不匹配")
    scaled = (x - np.asarray(model["mean"])) / model["scale"]
    logit = scaled @ np.asarray(model["weight"]) + model["bias"]
    return 1 / (1 + np.exp(-np.clip(logit, -60, 60)))


def decide(q, opts, vectors, vec, flow, first):
    model = json.loads(MODEL.read_bytes())
    risk = float(estimate(features(q, opts, vectors, vec, flow, first), model))
    return risk, risk >= model["threshold"]
