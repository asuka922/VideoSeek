"""Train and freeze selection on disjoint development sources. No validation labels here."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from localization.selector import FORMAT, MomentRanker, objective
from tools.check_evidence import lines, paired_delta

ARCHS = ("linear", "pool", "temporal")
SEEDS = (42, 123, 2026)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def arrays(folder, device):
    expected = json.loads((folder / "meta.json").read_bytes())["n"]
    tensors = tuple(
        torch.from_numpy(np.load(folder / (name + ".npy"))).to(device)
        for name in ("static", "seq", "interaction", "keep", "iou")
    )
    if any(len(t) != expected for t in tensors) or not tensors[3].any(1).all():
        raise ValueError("Incomplete candidate pool")
    return tensors


def metrics(order, y):
    flags = np.take_along_axis(y >= 0.5, order, axis=1)
    return {str(k): int(flags[:, :k].any(1).sum()) for k in (1, 2, 3, 6)}


def top(scores):
    return np.argsort(-scores, axis=1, kind="stable")


def policies(data):
    static, _, _, keep, _ = data
    x = static.cpu().numpy()
    valid = keep.cpu().numpy()

    # Normalize within a query. Each file appears twice on QVHighlights.
    def z(col):
        a = np.where(valid, x[:, :, col], np.nan)
        return (a - np.nanmean(a, axis=1, keepdims=True)) / np.maximum(
            np.nanstd(a, axis=1, keepdims=True), 1e-6
        )

    return {
        "same": top(np.where(valid, 0.0, -np.inf)),
        "switch": top(np.where(valid, x[:, :, 20], -np.inf)),
        "normalized": top(np.where(valid, z(10) + z(21), -np.inf)),
    }


@torch.no_grad()
def evaluate(net, data, shuffle=False):
    net.eval()
    static, seq, align, valid, y = data
    if shuffle:
        # A fixed permutation jointly permutes the two time-dependent inputs.
        perm = [3, 0, 6, 2, 7, 5, 1, 4]
        seq = seq[:, :, perm]
        align = align[:, :, perm]
    scores, cover = net(static, seq, align, valid)
    order = top(scores.cpu().numpy())
    values = cover.sigmoid()
    brier = ((values - (y >= 0.5).any(1).float()) ** 2).mean().item()
    return (
        {
            "loss": round(objective(scores, cover, y, valid).item(), 6),
            "brier": round(brier, 6),
            "hits": metrics(order, y.cpu().numpy()),
        },
        order,
        values.cpu().numpy(),
    )


def fit(train, dev, centroid, kind, seed, path, epochs):
    start = time.perf_counter()
    torch.manual_seed(seed)
    device = train[0].device
    model = MomentRanker(kind).to(device)
    model.calibrate(train[0], train[1], train[3])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.012 if kind == "linear" else 0.003, weight_decay=0.05
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0003
    )
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        for idx in torch.randperm(len(train[0]), device=device).split(128):
            batch = [tensor[idx] for tensor in train]
            logits, cover = model(*batch[:4])
            loss = objective(logits, cover, batch[4], batch[3])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        scheduler.step()
        row, *_ = evaluate(model, dev)
        row.update({"epoch": epoch, "train": round(total / len(train[0]), 6)})
        history.append(row)
        if best is None or row["loss"] < best["loss"]:
            best = row
            torch.save(
                {
                    "format": FORMAT,
                    "kind": kind,
                    "seed": seed,
                    "epoch": epoch,
                    "weights": model.state_dict(),
                    "centroid": centroid,
                },
                path,
            )
    path.with_suffix(".json").write_text(json.dumps(history, indent=2))
    model.load_state_dict(
        torch.load(path, map_location=device, weights_only=True)["weights"]
    )
    _, order, _ = evaluate(model, dev)
    shuffled, other, _ = evaluate(model, dev, shuffle=True)
    record = {
        **best,
        "seed": seed,
        "kind": kind,
        "parameters": sum(p.numel() for p in model.parameters()),
        "shuffled": shuffled["hits"],
        "reordered": int(np.any(order[:, :2] != other[:, :2], axis=1).sum()),
        "seconds": round(time.perf_counter() - start, 3),
        "sha256": digest(path),
    }
    print(
        kind,
        seed,
        "epoch",
        best["epoch"],
        "loss",
        best["loss"],
        record["hits"],
        "permuted",
        record["shuffled"],
        "seconds",
        record["seconds"],
        flush=True,
    )
    return record, order


def compare(orders, labels, groups, target):
    def flags(name, k, fixed):
        idx = orders[name]
        if fixed:
            # The first observation is always A1, choose the next *distinct* proposal.
            idx = np.stack(
                [
                    np.zeros(len(idx), dtype=int),
                    np.where(idx[:, 0] == 0, idx[:, 1], idx[:, 0]),
                ],
                1,
            )
        return np.take_along_axis(labels >= 0.5, idx[:, :k], axis=1).any(1)

    table = {}
    for name in orders:
        row = {"hits": metrics(orders[name], labels)}
        for key, k, fixed in [
            ("one", 1, False),
            ("two", 2, False),
            ("fixed_first", 2, True),
        ]:
            a, b = flags(target, k, fixed), flags(name, k, fixed)
            row[key] = {
                "hits": int(b.sum()),
                "selected_minus_this": paired_delta(a, b, groups),
            }
        table[name] = row
    return table


def train_all(root, epochs):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = arrays(root / "train", device)
    dev = arrays(root / "dev", device)
    train_sources = {row["source"] for row in lines(root / "train" / "pool.jsonl")}
    groups = [row["source"] for row in lines(root / "dev" / "pool.jsonl")]
    if train_sources.intersection(groups):
        raise ValueError("Shared sources between train and dev")
    centroid = torch.from_numpy(np.load(root / "centroid.npy"))
    dest = root / "checkpoints"
    dest.mkdir(exist_ok=False)
    runs = {}
    orders = policies(dev)
    y = dev[-1].cpu().numpy()
    print("controls", {key: metrics(v, y) for key, v in orders.items()}, flush=True)
    for kind in ARCHS:
        for seed in SEEDS:
            name = f"{kind}-{seed}"
            runs[name], orders[name] = fit(
                train, dev, centroid, kind, seed, dest / (name + ".pt"), epochs
            )
    # Primary dev endpoint: @2 averaged over seeds. Prefer a simpler head within 1pp.
    means = {
        kind: np.mean([runs[f"{kind}-{s}"]["hits"]["2"] for s in SEEDS])
        for kind in ARCHS
    }
    kind = next(k for k in ARCHS if means[k] >= max(means.values()) - 0.01 * len(y))
    # Use the prespecified seed, never pick a lucky run.
    target = f"{kind}-{SEEDS[0]}"
    table = compare(orders, y, groups, target)
    record = {
        "runs": runs,
        "mean_dev_top2": means,
        "n": len(y),
        "sources": len(set(groups)),
        "constant_brier": round(float((y >= 0.5).any(1).var()), 6),
        "selected": target,
        "dev": table,
        "localizer_sha256": digest(Path("models/joint-42.pt")),
        "centroid_sha256": digest(root / "centroid.npy"),
    }
    (root / "selected.json").write_text(json.dumps(record, indent=2))
    print("selected", target, means, table[target]["hits"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--epochs", type=int, default=25)
    args = p.parse_args()
    torch.set_num_threads(4)
    train_all(args.root, args.epochs)
