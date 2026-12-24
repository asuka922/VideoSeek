"""Rank a pool of localized moments jointly, using only observations available at search time."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from videoseek.catalog import Catalog
from videoseek.rerank import features as global_features
from videoseek.video import LOCALIZER

ARTIFACT = Path("models/selector.pt")
FORMAT = 1
FILES = 3
PER_FILE = 2
SLOTS = FILES * PER_FILE
STEPS = 8
# Per-candidate global, temporal and query-relative features. No source IDs or labels.
BASE_DIM = 10 + 10 + 13
STEP_DIM = 5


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


def describe(matrix, text, centroid, retrieval_score, spans, relevance):
    """Return independent rows for up to two proposals, and their ordered local evidence."""
    corrected = centered(text, centroid)
    sim = np.einsum("ij,j->i", matrix, text)
    adj = np.einsum("ij,j->i", matrix, corrected)
    prob = np.asarray(relevance, dtype=np.float32)
    peaks = np.r_[
        global_features(matrix, text, float(sim.max())),
        global_features(matrix, corrected, float(retrieval_score)),
    ]
    delta = np.r_[0.0, 1.0 - np.einsum("ij,ij->i", matrix[:-1], matrix[1:])]
    result = []
    for j, (a, b, score) in enumerate(spans[:PER_FILE]):
        start, end = int(a // 2), min(len(sim), int(np.ceil(b / 2)))
        window = slice(start, end)
        n = end - start
        # Sample at bin centers, allowing repeats on very short clips.
        pos = start + ((np.arange(STEPS) + 0.5) * n / STEPS).astype(int)
        other = spans[1 - j][2] if len(spans) >= 2 else score
        context = np.r_[sim[max(0, start - 3) : start], sim[end : end + 3]]
        stats = np.r_[
            peaks,
            float(j == 0),
            score,
            score - other,
            score / np.sqrt(n),
            n / len(sim),
            sim[window].mean(),
            sim[window].max(),
            sim[window].mean() - (context.mean() if len(context) else sim.mean()),
            adj[window].mean(),
            adj[window].max(),
            prob[window].mean(),
            prob[window].max(),
            prob.mean(),
        ]
        motion = np.stack(
            [sim[pos], adj[pos], prob[pos], delta[pos], sim[pos] - sim.mean()], axis=-1
        )
        # Retain the full feature interaction rather than just a single CLIP cosine.
        aligned = matrix[pos] * text[None, :] * 512.0
        result.append((stats.astype("f"), motion.astype("f"), aligned.astype("f")))
    return result


def pack(descriptors):
    if not 0 < len(descriptors) <= SLOTS:
        raise ValueError("Expected 1 to 6 proposals")
    keep = np.arange(SLOTS) < len(descriptors)
    # Mirror the training feature cache exactly, including FP16 quantization of interactions.
    xs = [
        np.zeros((SLOTS, *v.shape), dtype)
        for v, dtype in zip(
            descriptors[0], (np.float32, np.float32, np.float16), strict=True
        )
    ]
    for i, row in enumerate(descriptors):
        for x, v in zip(xs, row, strict=True):
            x[i] = v
    return (*xs, keep)


class MomentRanker(nn.Module):
    """Slot-independent linear control, pooled MLP, or a query-conditioned temporal head."""

    def __init__(self, kind):
        super().__init__()
        if kind not in ("linear", "pool", "temporal"):
            raise ValueError("Unknown ranker")
        self.kind = kind
        self.register_buffer("mean", torch.zeros(BASE_DIM + STEP_DIM))
        self.register_buffer("scale", torch.ones(BASE_DIM + STEP_DIM))
        self.skip = nn.Linear(BASE_DIM, 1)
        if kind != "linear":
            self.align = nn.Linear(512, 12, bias=False)
            self.mix = nn.Conv1d(
                12 + STEP_DIM,
                16,
                3 if kind == "temporal" else 1,
                padding=1 if kind == "temporal" else 0,
            )
            self.head = nn.Sequential(
                nn.Linear(BASE_DIM + 32, 32),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(32, 1),
            )
        # Learn when a real retrieval pool is empty, separately from the ordering.
        self.cover = nn.Linear(BASE_DIM * 2, 1)

    @torch.no_grad()
    def calibrate(self, static, seq, valid):
        stats = [static[valid], seq[valid].flatten(0, 1)]
        self.mean.copy_(torch.cat([v.mean(0) for v in stats]))
        self.scale.copy_(
            torch.cat([v.std(0, unbiased=False) for v in stats]).clamp_min(1e-5)
        )

    def forward(self, static, seq, aligned, valid):
        x = ((static - self.mean[:BASE_DIM]) / self.scale[:BASE_DIM]).clamp(-6, 6)
        logits = self.skip(x)
        if self.kind != "linear":
            times = ((seq - self.mean[BASE_DIM:]) / self.scale[BASE_DIM:]).clamp(-6, 6)
            z = torch.cat([times, self.align(aligned.float())], -1)
            h = F.gelu(self.mix(z.flatten(0, 1).transpose(1, 2)))
            h = torch.cat([h.mean(-1), h.amax(-1)], -1).view(*x.shape[:2], 32)
            logits = logits + self.head(torch.cat([x, h], -1))
        mask = valid.unsqueeze(-1)
        context = torch.cat(
            [
                x.masked_fill(~mask, -8).amax(1),
                (x * mask).sum(1) / mask.sum(1).clamp_min(1),
            ],
            -1,
        )
        return logits.squeeze(-1).masked_fill(~valid, -1e4), self.cover(
            context
        ).squeeze(-1)


def objective(logits, coverage, overlap, valid):
    """Never force a non-match to rank first. Multiple overlapping correct spans are allowed."""
    positive = (overlap >= 0.5) & valid
    covered = positive.any(1)
    loss = F.binary_cross_entropy_with_logits(coverage, covered.float())
    if covered.any():
        scores = logits[covered].masked_fill(~valid[covered], -1e4)
        log_pos = scores.masked_fill(~positive[covered], -1e4).logsumexp(1)
        loss = 0.2 * loss + (scores.logsumexp(1) - log_pos).mean()
    return loss


@lru_cache(maxsize=1)
def restore(path=ARTIFACT):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != FORMAT or tuple(state["centroid"].shape) != (512,):
        raise ValueError("Incompatible moment ranker")
    expected = state.get("localizer_sha256")
    if expected:
        with LOCALIZER.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError("Selector and localizer weights do not match")
    net = MomentRanker(state["kind"])
    net.load_state_dict(state["weights"])
    net.prior = float(state.get("prior", 0.0))
    return net.eval(), state["centroid"].numpy()


@torch.inference_mode()
def rank(net, descriptors):
    features = pack(descriptors)
    logits, cover = net(*(torch.from_numpy(x[None]) for x in features))
    scores = with_prior(
        logits, torch.from_numpy(features[0][None]), getattr(net, "prior", 0.0)
    )
    return scores[0, : len(descriptors)].numpy(), float(cover.sigmoid().item())


def with_prior(logits, static, alpha):
    # Express changes in retrieval cosine in units of 0.01; only differences matter.
    return logits + alpha * (static[..., 10] - static[:, 0:1, 10]) * 100.0
