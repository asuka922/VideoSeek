import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from localization.network import Localizer, objective
from videoseek.features import records


def split_rows(rows):
    def source(r):
        return r["vid"].rsplit("_", 2)[0]

    train = records("train")
    assert rows[: len(train)] == train
    assert not {source(r) for r in train} & {source(r) for r in rows[len(train) :]}
    dev = np.array(
        [
            int(hashlib.sha256(source(r).encode()).hexdigest(), 16) % 10 == 0
            for r in train
        ]
    )
    return np.where(~dev)[0], np.where(dev)[0], np.arange(len(train), len(rows))


def load():
    rows = records("train") + records("val")
    with np.load("data/signals.npz") as z:
        assert z["ids"].tolist() == [r["qid"] for r in rows]
        tensors = tuple(torch.from_numpy(z[k]) for k in ("x", "mask", "y"))
    return rows, split_rows(rows), tensors


def fit(variant, seed, epochs, splits, data, *, output=None):
    torch.manual_seed(seed)
    train, dev, _ = splits
    x, m, y = data
    model = Localizer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0003
    )
    best = float("inf")
    history = []
    name = f"{variant}-{seed}"
    models = output if output else Path("models")
    reports = output if output else Path("results")
    models.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    print(
        name,
        len(train),
        len(dev),
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    for epoch in range(epochs):
        tick = time.perf_counter()
        model.train()
        costs = []
        for idx in torch.as_tensor(train)[torch.randperm(len(train))].split(128):
            optimizer.zero_grad(set_to_none=True)
            cost = objective(model(x[idx], m[idx]), y[idx], m[idx], variant)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            costs.append(cost.item())
        scheduler.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat(
                [model(x[i], m[i]) for i in torch.as_tensor(dev).split(128)]
            )
            val = objective(pred, y[dev], m[dev], variant).item()
        if val < best:
            best = val
            torch.save(model.state_dict(), models / f"{name}.pt")
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": np.mean(costs),
                "dev_loss": val,
                "seconds": round(time.perf_counter() - tick, 2),
            }
        )
        print(name, epoch + 1, round(val, 5), history[-1]["seconds"], flush=True)
        (reports / f"{name}.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["region", "joint", "rank"],
        default=["region", "joint", "rank"],
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    Path("results").mkdir(exist_ok=True)
    _, splits, data = load()
    for seed in args.seeds:
        for variant in args.variants:
            fit(variant, seed, args.epochs, splits, data)
