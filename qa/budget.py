"""Fit a pre-review error detector and separately replay fixed predictions under a call budget."""

import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from tools.check_evidence import paired_delta, ratio

from .cache import CACHE
from .fit import OUT, logs
from .prepare import read
from .risk import FEATURES, MODEL, estimate, features
from .signals import encode_phrases, phrases


def inputs(split):
    rows = read(split)
    initial = logs("vlm", split)
    assert len(rows) == len(initial)
    vectors = encode_phrases([s for r in rows for s in phrases(r["q"], r["opts"])])
    bank = {}
    x, confidence = [], []
    for r in rows:
        vid = r["video"]
        if vid not in bank:
            with np.load(CACHE / (vid + ".npz")) as z:
                bank[vid] = (z["vec"], z["flow"])
        a = initial[r["id"]]
        assert a["video"] == vid
        x.append(features(r["q"], r["opts"], vectors, *bank[vid], a))
        confidence.append(np.exp(max(a["logits"])))
    return rows, np.stack(x), np.array(confidence)


def train():
    r, x, _ = inputs("train")
    s, v, _ = inputs("dev")
    mistakes = {
        json.loads(line)["id"]
        for line in (OUT / "failures-train.jsonl").read_bytes().splitlines()
    }
    raw = logs("vlm", "train")
    assert mistakes == {i["id"] for i in r if raw[i["id"]]["pick"] != i["gold"]}
    y = torch.tensor([i["id"] in mistakes for i in r], dtype=torch.float64)
    dev = logs("vlm", "dev")
    d = torch.tensor([dev[i["id"]]["pick"] != i["gold"] for i in s], dtype=y.dtype)
    mean, scale = x.mean(0), x.std(0).clip(1e-5)

    def design(matrix):
        return torch.from_numpy(
            np.column_stack(((matrix - mean) / scale, np.ones(len(matrix))))
        )

    a, b = design(x), design(v)
    w = torch.zeros(a.size(1), dtype=y.dtype, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.03)
    best = None
    for step in range(300):
        opt.zero_grad()
        loss = (
            F.binary_cross_entropy_with_logits(a @ w, y) + 0.005 * w[:-1].square().sum()
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            val = F.binary_cross_entropy_with_logits(b @ w, d).item()
            if best is None or val < best["dev_bce"]:
                best = {
                    "step": step + 1,
                    "dev_bce": val,
                    "weight": w[:-1].tolist(),
                    "bias": w[-1].item(),
                }
    best.update(
        features=FEATURES,
        mean=mean.tolist(),
        scale=scale.tolist(),
        train=len(r),
        failures=len(mistakes),
        dev=len(s),
        policy="median dev risk for an approximate 50% review budget",
        manifest_sha256=hashlib.sha256((OUT / "split.json").read_bytes()).hexdigest(),
    )
    best["threshold"] = float(np.median(estimate(v, best)))
    MODEL.write_text(json.dumps(best, indent=2), encoding="utf8")
    return best


def evaluate(model):
    rows, x, conf = inputs("test")
    risks = estimate(x, model)
    gate = risks >= model["threshold"]
    # This exact-budget comparison is batch-only. It never uses a test label.
    low = np.zeros(len(rows), dtype=bool)
    low[np.argsort(conf, kind="stable")[: gate.sum()]] = True
    saved = [json.loads(s) for s in (OUT / "replay.jsonl").read_bytes().splitlines()]
    assert [(r["id"], r["gold"]) for r in rows] == [(r["id"], r["gold"]) for r in saved]
    raw = logs("vlm", "test")
    dense = logs("dense", "test")
    assert all(
        raw[r["id"]]["pick"] == r["base"] and dense[r["id"]]["pick"] == r["dense"]
        for r in saved
    )
    base = np.array([r["base"] == r["gold"] for r in saved])
    full = np.array([r["selected"] == r["gold"] for r in saved])
    groups = [r["group"] for r in rows]
    metrics = {}
    for mode, mask in (
        ("never", np.zeros_like(gate)),
        ("confidence_at_same_cost", low),
        ("risk", gate),
        ("always", np.ones_like(gate)),
    ):
        hits = np.where(mask, full, base)
        metrics[mode] = {
            "accuracy": ratio(hits),
            "reviewed": int(mask.sum()),
            "total_vlm_calls": len(gate) + int(mask.sum()),
            "failures_covered": ratio(mask[~base]),
            "prompt_tokens": sum(
                raw[r["id"]]["prompt_tokens"] + int(m) * dense[r["id"]]["prompt_tokens"]
                for m, r in zip(mask, rows, strict=True)
            ),
            "vs_first": paired_delta(hits, base, groups),
        }
    metrics["risk_vs_confidence"] = paired_delta(
        np.where(gate, full, base), np.where(low, full, base), groups
    )
    metrics["risk_vs_always"] = paired_delta(np.where(gate, full, base), full, groups)
    metrics["risk_model_sha256"] = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    (OUT / "budget.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    (OUT / "budget.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "id": r["id"],
                    "risk": float(p),
                    "review": bool(g),
                    "confidence_review": bool(l),
                    "pick": r["selected"] if g else r["base"],
                }
            )
            + "\n"
            for r, p, g, l in zip(saved, risks, gate, low, strict=True)
        ),
        encoding="utf8",
    )
    print(metrics)


if __name__ == "__main__":
    torch.set_num_threads(2)
    evaluate(train())
