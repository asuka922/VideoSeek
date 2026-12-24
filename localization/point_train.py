"""Fit a temporal citation model on separately sampled validation sources with human time labels."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from localization import point
from qa.next_index import Bank
from qa.next_infer import lines
from qa.next_score import hit
from videoseek.assets import sha

SEEDS = (42, 123, 2026)
KINDS = ("linear", "frame", "temporal")


def targets(length, seconds, windows):
    """Fractional union coverage of each real two-second bin; multiple disjoint answers are allowed."""
    edges = np.minimum(2 * np.arange(length + 1, dtype=np.float64), seconds)
    edges[-1] = seconds
    mass = np.zeros(length)
    until = 0.0
    for a, b in sorted(windows):
        lo = max(a, until, 0.0)
        hi = min(b, seconds)
        if hi <= lo:
            continue
        mass += np.maximum(0, np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]))
        until = hi
    if not np.any(mass) or np.any(np.diff(edges) <= 0):
        raise ValueError("empty or mismatched time reference")
    fraction = mass / np.diff(edges)
    return (mass / mass.sum()).astype("float32"), fraction.astype("float32")


class Dataset:
    def __init__(self, folder):
        bank = Bank(folder)
        self.sources = set(bank.names)
        self.rows = bank.rows
        self.labels = lines(folder / "labels.jsonl")
        self.seconds = bank.seconds
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if sha(folder / "labels.jsonl") != manifest["labels"]:
            raise ValueError("unexpected labels")
        if len(self.labels) != len(self.rows):
            raise ValueError("incomplete supervision")
        n = len(bank.rows)
        limit = max(map(len, bank.features.values()))
        self.x = torch.zeros((n, limit, point.N_FEATURES))
        self.target = torch.zeros(n, limit)
        self.occupancy = torch.zeros(n, limit)
        self.mask = torch.zeros(n, limit, dtype=torch.bool)
        self.centers = torch.zeros(n, limit, dtype=torch.bool)
        for i, (r, lbl, v) in enumerate(
            zip(self.rows, self.labels, bank.vectors, strict=True)
        ):
            key = r["video"]
            if r["id"] != lbl["id"] or key != lbl["video"]:
                raise ValueError("wrong target")
            matrix = bank.features[key]
            duration = bank.seconds[key]
            x = point.signals(matrix, v, r["question"], duration)
            y, t = targets(len(x), duration, lbl["windows"])
            self.x[i, : len(x)] = torch.from_numpy(x)
            self.target[i, : len(x)] = torch.from_numpy(y)
            self.occupancy[i, : len(x)] = torch.from_numpy(t)
            self.mask[i, : len(x)] = True
            self.centers[i, : len(x)] = torch.tensor(
                [hit(t, lbl) for t in point.grid(len(x), duration)]
            )


def loss(score, mask, target, occupancy):
    # CE predicts probability mass over the timeline. BCE also accounts for short fragments.
    loc = -(F.log_softmax(score, dim=1) * target).sum(1)
    logits = score.masked_fill(~mask, 0.0)
    penalty = F.binary_cross_entropy_with_logits(logits, occupancy, reduction="none")
    return (loc + 0.25 * ((penalty * mask).sum(1) / mask.sum(1))).mean()


def top_one(scores, data):
    return int(
        data.centers.gather(
            1, scores.masked_fill(~data.mask, -1e4).argmax(1, keepdim=True)
        ).sum()
    )


def summary(scores, data):
    result = {
        "n": len(data.rows),
        "top1": top_one(scores, data),
        "spread3": 0,
        "spread6": 0,
    }
    for i, (v, r) in enumerate(zip(scores.numpy(), data.labels, strict=True)):
        duration = data.seconds[r["video"]]
        first = point.propose(v[data.mask[i].numpy()], duration)
        second = point.propose(v[data.mask[i].numpy()], duration, seen=first)
        result["spread3"] += any(hit(t, r) for t in first)
        result["spread6"] += any(hit(t, r) for t in first + second)
    return result


def one(train, dev, out, kind, seed, epochs):
    torch.manual_seed(seed)
    net = point.PointRanker(kind)
    with torch.no_grad():
        items = train.x[train.mask]
        net.mean.copy_(items.mean(0))
        net.scale.copy_(items.std(0).clamp(min=0.003))
    # A linear residual starts from normalized dual-text similarity.
    with torch.no_grad():
        net.direct.weight.zero_()
        net.direct.weight[0, 3] = 0.5
        net.direct.bias.fill_(-1.0)
    lr = 0.018 if kind == "linear" else 0.003
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    best = float("inf")
    path = out / f"{kind}-{seed}.pt"
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        for ids in torch.randperm(len(train.rows)).split(64):
            mask = train.mask[ids]
            logits = net(train.x[ids], mask)
            objective = loss(logits, mask, train.target[ids], train.occupancy[ids])
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(objective.detach()) * len(ids)
        schedule.step()
        net.eval()
        with torch.no_grad():
            score = net(dev.x, dev.mask)
            val = float(loss(score, dev.mask, dev.target, dev.occupancy))
            history.append(
                {
                    "epoch": epoch,
                    "train": total / len(train.rows),
                    "dev": val,
                    "top1": top_one(score, dev),
                }
            )
            if val < best:
                best = val
                saved = {
                    "format": point.FORMAT,
                    "features": point.N_FEATURES,
                    "kind": kind,
                    "seed": seed,
                    "epoch": epoch,
                    "state": net.state_dict(),
                }
                torch.save(saved, path)
    model = point.restore(path)
    with torch.no_grad():
        result = summary(model(dev.x, dev.mask), dev)
    result.update(
        seed=seed,
        kind=kind,
        params=sum(p.numel() for p in model.parameters()),
        best_epoch=min(history, key=lambda v: v["dev"])["epoch"],
        dev_loss=best,
        sha256=sha(path),
    )
    path.with_suffix(".json").write_text(
        json.dumps({"best": result, "epochs": history}, indent=2), encoding="utf8"
    )
    print(
        kind,
        seed,
        result["best_epoch"],
        result["top1"],
        result["spread3"],
        result["spread6"],
        round(best, 4),
        flush=True,
    )
    return result


def train(root, out, epochs):
    torch.set_num_threads(3)
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    # Fixed paths, to keep a report split out of fitting and model choice.
    train_set = Dataset(root / "fit")
    dev = Dataset(root / "dev")
    if train_set.sources & dev.sources:
        raise ValueError("source overlap")
    baselines = {
        "question": summary(dev.x[:, :, 0], dev),
        "expanded": summary(dev.x[:, :, 3], dev),
        "middle": summary(-dev.x[:, :, 16], dev),
    }
    print("baselines", baselines, flush=True)
    trials = []
    for kind in KINDS:
        for seed in SEEDS:
            trials.append(one(train_set, dev, out, kind, seed, epochs))
    # Compare families by average validation loss. Seed 42 is the fixed deployment seed.
    dev_loss = {
        k: float(np.mean([r["dev_loss"] for r in trials if r["kind"] == k]))
        for k in KINDS
    }
    family = min(dev_loss, key=dev_loss.get)
    filename = f"{family}-{SEEDS[0]}.pt"
    report = {
        "baselines": baselines,
        "models": trials,
        "dev_loss": dev_loss,
        "candidate": filename,
        "fit": len(train_set.rows),
        "dev": len(dev.rows),
        "fit_sources": len(train_set.sources),
        "dev_sources": len(dev.sources),
        "seconds": round(time.perf_counter() - start, 2),
    }
    (out / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("candidate", filename, "seconds", report["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    train(**vars(parser.parse_args()))
