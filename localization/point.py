"""Estimate the temporal support for an answer from frozen two-second CLIP features.

The scorer is query-conditioned but never sees a correct option, time label or source ID.
It can either propose a new observation or rank a list of frames already acquired.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from videoseek.features import unit

WEIGHT = Path("models/point.pt")
FORMAT = 1
PATTERNS = tuple(
    re.compile(s, re.IGNORECASE)
    for s in (
        r"\bbefore\b|之前",
        r"\bafter\b|之后",
        r"\b(?:first|beginning|start)\b|开始",
        r"\b(?:last|end|finally)\b|最后",
        r"\b(?:while|when|during)\b|同时",
        r"\b(?:why|reason)\b|为什么",
        r"\bhow\b|如何",
    )
)
N_FEATURES = 17 + 2 * len(PATTERNS)


def normalize(x):
    return (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 0.004)


def grid(n, seconds):
    edges = np.minimum(2 * np.arange(n + 1, dtype=np.float64), seconds)
    edges[-1] = seconds
    return (edges[1:] + edges[:-1]) / 2


def signals(matrix, texts, question, seconds):
    # Row zero is the question; the remaining rows are question + each option in turn.
    if len(matrix) == 0 or len(texts) < 3 or len(texts) > 6 or seconds <= 0:
        raise ValueError("expected video features and two to five options")
    n = len(matrix)
    sim = matrix @ texts.T
    q = sim[:, 0]
    opt = sim[:, 1:]
    x = matrix @ unit(texts[0] + texts[1:].mean(0))
    z = normalize(x)
    change = np.r_[0.0, 1.0 - np.einsum("ij,ij->i", matrix[:-1], matrix[1:])]
    before = np.r_[z[0], z[:-1]]
    after = np.r_[z[1:], z[-1]]
    rel = grid(n, seconds) / seconds - 0.5
    stats = [
        q,
        x,
        normalize(q),
        z,
        opt.max(1),
        opt.min(1),
        opt.std(1),
        normalize(opt).max(1),
        normalize(opt).min(1),
        before,
        after,
        z - before,
        after - z,
        change,
        normalize(change),
        rel,
        abs(rel),
    ]
    for regex in PATTERNS:
        value = float(bool(regex.search(question)))
        stats.extend([rel * value, (after - before) * value])
    arr = np.stack(stats, axis=1).astype("float32")
    if not np.isfinite(arr).all() or arr.shape != (n, N_FEATURES):
        raise ValueError("bad point features")
    return arr


class PointRanker(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.register_buffer("mean", torch.zeros(N_FEATURES))
        self.register_buffer("scale", torch.ones(N_FEATURES))
        self.direct = nn.Linear(N_FEATURES, 1)
        if kind not in ("linear", "frame", "temporal"):
            raise ValueError("unknown temporal architecture")
        if kind != "linear":
            self.projection = nn.Sequential(
                nn.Linear(N_FEATURES, 24), nn.GELU(), nn.Dropout(0.15)
            )
            width = 3 if kind == "temporal" else 1
            self.context = nn.Sequential(
                nn.Conv1d(24, 24, width, padding=width // 2),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Conv1d(24, 1, 1),
            )

    def forward(self, x, mask):
        x = ((x - self.mean) / self.scale).clamp(-6.0, 6.0)
        x = x * mask.unsqueeze(2)
        score = self.direct(x).squeeze(2)
        if self.kind != "linear":
            hidden = self.projection(x) * mask.unsqueeze(2)
            score = score + self.context(hidden.transpose(1, 2)).squeeze(1)
        return score.masked_fill(~mask, -1e4)


@lru_cache(maxsize=2)
def restore(path=WEIGHT):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format"] != FORMAT or data["features"] != N_FEATURES:
        raise ValueError("incompatible evidence pointer")
    net = PointRanker(data["kind"])
    net.load_state_dict(data["state"])
    return net.eval()


@torch.inference_mode()
def scores(net, features):
    if net is None:
        return features[:, 3]
    x = torch.as_tensor(features)
    mask = torch.ones((1, len(x)), dtype=torch.bool)
    return net(x.unsqueeze(0), mask)[0].numpy()


def evidence(scores, seconds, frames):
    """Always return one of the actual decoded frame times. Never cite a proposal."""
    if not frames or any(
        t < 0 or t > seconds + 0.01 or not np.isfinite(t) for t in frames
    ):
        raise ValueError("missing or invalid observations")
    positions = grid(len(scores), seconds)
    values = np.interp(frames, positions, scores)
    return frames[int(np.argmax(values))]


def propose(scores, seconds, seen=(), count=3):
    """Spread high-relevance samples apart, then fill short videos from the largest gaps."""
    centers = grid(len(scores), seconds)
    priority = np.argsort(-np.asarray(scores), kind="stable")
    picked = []
    for gap in (min(seconds / 8, 6.0), min(seconds / 16, 2.0), 0.08):
        for i in priority:
            t = float(centers[i])
            if any(abs(t - u) < gap for u in [*seen, *picked]):
                continue
            picked.append(t)
            if len(picked) == count:
                return sorted(picked)
    dense = list(seconds * (np.arange(24) + 0.5) / 24)
    while len(picked) < count:
        picked.append(
            float(
                max(
                    dense,
                    key=lambda t: min(
                        (abs(t - u) for u in [*seen, *picked]), default=seconds
                    ),
                )
            )
        )
    return sorted(picked)
