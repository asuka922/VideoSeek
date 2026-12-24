"""Learn a budget for the first visual review using temporal coverage as proxy."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from localization.decode import iou

WEIGHTS = Path("models/review-policy.json")


def features(spans):
    triple = (spans + [spans[-1]] * 2)[:3]
    a, b, c = triple
    widths = [(w[1] - w[0]) / 150 for w in triple]
    scores = [w[2] for w in triple]
    return [
        *widths,
        *scores,
        scores[0] - scores[1],
        scores[1] - scores[2],
        iou(a, [b[:2]]),
        iou(a, [c[:2]]),
        iou(b, [c[:2]]),
        abs(b[0] - a[0]) / 150,
        abs(c[0] - a[0]) / 150,
        float(a[0] == 0),
    ]


@lru_cache
def params():
    return {k: np.array(v) for k, v in json.loads(WEIGHTS.read_text()).items()}


def budget(spans):
    if not WEIGHTS.is_file():
        return min(1, len(spans))
    p = params()
    x = (np.asarray(features(spans)) - p["mean"]) / p["std"]
    hidden = np.maximum(x @ p["w1"].T + p["b1"], 0)
    score = float((hidden @ p["w2"].T + p["b2"]).item())
    return min(len(spans), 3 if score >= p["threshold"] else 1)


def fit():
    import torch
    from torch import nn

    from localization.decode import decode
    from localization.evaluate import infer
    from localization.train import load

    torch.set_num_threads(4)
    torch.manual_seed(42)
    rows, (train, dev, val), (x, mask, _) = load()
    pred = infer("joint-42", x, mask)
    weight = json.loads(Path("results/report.json").read_text())["runs"]["joint-42"][
        "param"
    ]
    spans = [decode(z[:n], "joint", weight) for z, n in zip(pred, mask.sum(1).tolist())]
    # Match precision of online responses, including when no third proposal exists.
    for seq in spans:
        for s in seq:
            s[2] = round(s[2], 3)
    hits = np.array(
        [
            [iou(w, r["relevant_windows"]) >= 0.5 for w in (seq + [seq[-1]] * 2)[:3]]
            for r, seq in zip(rows, spans)
        ]
    )
    benefit = ~hits[:, 0] & hits[:, 1:].any(1)
    x = torch.tensor([features(seq) for seq in spans], dtype=torch.float32)
    y = torch.tensor(benefit, dtype=torch.float32)
    mean = x[train].mean(0)
    std = x[train].std(0).clamp(min=1e-6)
    x = (x - mean) / std
    net = nn.Sequential(nn.Linear(x.size(1), 24), nn.ReLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    loss = nn.BCEWithLogitsLoss()
    best = float("inf")
    history = []
    for epoch in range(25):
        for idx in torch.as_tensor(train)[torch.randperm(len(train))].split(128):
            opt.zero_grad()
            cost = loss(net(x[idx]).flatten(), y[idx])
            cost.backward()
            opt.step()
        with torch.no_grad():
            logits = net(x[dev]).flatten()
            value = loss(logits, y[dev]).item()
            history.append(round(value, 6))
            if value < best:
                best = value
                data = {
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                    "w1": net[0].weight.tolist(),
                    "b1": net[0].bias.tolist(),
                    "w2": net[2].weight.tolist(),
                    "b2": net[2].bias.tolist(),
                    "threshold": torch.quantile(logits, 0.60).item(),
                }
                WEIGHTS.write_text(json.dumps(data))
    params.cache_clear()

    def evaluate(ids):
        n = np.array([budget(spans[i]) for i in ids])
        sizes = np.array([min(3, len(spans[i])) for i in ids])
        top1 = hits[ids, 0]
        top3 = hits[ids].any(1)
        adaptive = np.where(n > 1, top3, top1)
        # Expected recall of choosing the same number of expansions uniformly.
        return {
            "queries": len(ids),
            "beneficial": int(benefit[ids].sum()),
            "top1": round(100 * top1.mean(), 3),
            "top3": round(100 * top3.mean(), 3),
            "random_equal_expansion_expected": round(
                100 * (top1.mean() + (n > 1).mean() * benefit[ids].mean()), 3
            ),
            "adaptive": round(100 * adaptive.mean(), 3),
            "expanded": int((n > 1).sum()),
            "mean_windows": round(n.mean(), 4),
            "windows_saved_pct": round(100 * (1 - n.sum() / sizes.sum()), 2),
        }

    report = {
        "train": len(train),
        "positive_train": int(benefit[train].sum()),
        "dev_loss": history,
        "dev": evaluate(dev),
        "val": evaluate(val),
    }
    Path("results/policy.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    fit()
