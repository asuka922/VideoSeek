"""Train a listwise cross-video ranker on train-only hard negatives. No gold injection."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from localization.train import split_rows
from tools.check_evidence import paired_delta
from videoseek.catalog import Catalog
from videoseek.features import records, unit
from videoseek.rerank import SHORTLIST, WEIGHTS, features, score, weights


def mine(rows, vectors):
    keys = list(dict.fromkeys(r["vid"] for r in rows))
    with np.load("data/video.npz") as store:
        mats = {key: unit(store[key]) for key in keys}
    cat = Catalog.build(mats)
    text = np.stack([vectors[r["qid"]] for r in rows])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dense = torch.from_numpy(cat.vectors).to(dev)
    indices = []
    for chunk in torch.from_numpy(text).split(64):
        sim = (chunk.to(dev) @ dense.T).cpu().numpy()
        scores = np.maximum.reduceat(sim, cat.offsets, axis=1)
        indices.extend(np.argsort(-scores, kind="stable")[:, :SHORTLIST])
    result, labels, vids = [], [], []
    for row, q, choices in zip(rows, text, indices, strict=True):
        ids = [keys[j] for j in choices]
        labels.append(ids.index(row["vid"]) if row["vid"] in ids else -1)
        # Recompute exact scores within the shortlist using the same online features.
        candidates = []
        for i, key in zip(choices, ids, strict=True):
            start = cat.offsets[i]
            coarse = np.einsum(
                "ij,j->i", cat.vectors[start : start + cat.lengths[i]], q
            ).max()
            candidates.append(features(mats[key], q, coarse))
        result.append(candidates)
        vids.append(ids)
    labels = np.asarray(labels)
    print(
        "queries, videos, positives recalled:",
        len(rows),
        len(keys),
        int((labels >= 0).sum()),
        flush=True,
    )
    return np.array(result), labels, vids


def fit(train, dev):
    x, y, _ = train
    v, t, _ = dev
    x, y = x[y >= 0], y[y >= 0]
    v, t = v[t >= 0], t[t >= 0]
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clip(min=1e-6)
    tr = torch.from_numpy((x - mean) / std)
    va = torch.from_numpy((v - mean) / std)
    coef = torch.zeros(x.shape[-1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([coef], lr=0.025)
    best = float("inf")
    state = None
    for step in range(500):
        opt.zero_grad()
        loss = (
            F.cross_entropy(tr @ coef, torch.from_numpy(y).long())
            + 0.001 * coef.square().sum()
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            dev_loss = F.cross_entropy(va @ coef, torch.from_numpy(t).long()).item()
            if dev_loss < best:
                best = dev_loss
                state = {
                    "coef": coef.tolist(),
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                    "step": step + 1,
                    "dev_loss": best,
                    "train_recalled": len(y),
                    "dev_recalled": len(t),
                }
    return state


def evaluate(rows, data, state):
    x, labels, ids = data
    params = [np.array(state[k]) for k in ("coef", "mean", "std")]
    order = np.argsort(-score(x, params), axis=1, kind="stable")
    # Single-video top spans are unchanged by video order, so exact-match scoring
    # can reuse the frozen localizer predictions. Missing target always counts zero.
    pred = {
        r["qid"]: r
        for r in map(
            json.loads, Path("results/predictions.jsonl").read_bytes().splitlines()
        )
    }
    from localization.decode import iou

    per = []
    for j, row in enumerate(rows):
        p = pred[row["qid"]]
        assert p["vid"] == row["vid"]
        span = p["predictions"]["joint-42"][0][:2]
        overlap = iou(span, row["relevant_windows"])
        before = int(labels[j]) + 1
        after = int(np.argmax(order[j] == labels[j])) + 1 if before else 0
        per.append(
            {
                "qid": row["qid"],
                "source": row["vid"].rsplit("_", 2)[0],
                "target": row["vid"],
                "before": before,
                "after": after,
                "top1_before": ids[j][0],
                "top1_after": ids[j][order[j, 0]],
                "target_span": span,
                "iou": overlap,
            }
        )
    stats = {}
    for k in (1, 3, 5, 10):
        for joint in (False, True):
            flags = {
                m: [0 < r[m] <= k and (not joint or r["iou"] >= 0.5) for r in per]
                for m in ("before", "after")
            }
            stats[("joint" if joint else "video") + f"@{k}"] = {
                **{
                    m: {"hits": sum(vals), "pct": round(np.mean(vals) * 100, 3)}
                    for m, vals in flags.items()
                },
                **paired_delta(
                    flags["after"], flags["before"], [r["source"] for r in per]
                ),
            }
    return stats, per


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rows = records("train") + records("val")
    splits = split_rows(rows)
    with np.load("data/text.npz") as t:
        vectors = dict(zip(t["ids"], t["vectors"]))
    train, dev, val = ([rows[i] for i in s] for s in splits)
    state = fit(mine(train, vectors), mine(dev, vectors))
    WEIGHTS.write_text(json.dumps(state, indent=2))
    weights.cache_clear()
    stats, per = evaluate(val, mine(val, vectors), state)
    dest = Path("results/evidence")
    dest.mkdir(parents=True, exist_ok=True)
    output = {
        "queries": len(val),
        "videos": len({r["vid"] for r in val}),
        "shortlist": SHORTLIST,
        "train": len(train),
        "dev": len(dev),
        "metrics": stats,
    }
    (dest / "catalog.json").write_text(json.dumps(output, indent=2))
    (dest / "catalog.jsonl").write_text("".join(json.dumps(r) + "\n" for r in per))
    print(stats["video@1"], stats["joint@1"])


if __name__ == "__main__":
    main()
