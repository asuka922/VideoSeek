"""Tune on held-out training sources, then score the official validation split."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from localization.decode import decode, score
from localization.network import restore
from localization.train import load

METRICS = ["R1@0.5", "R1@0.7", "mIoU", "R5@0.5"]
GRID = {
    "fixed": [4, 8, 12, 16, 24, 32],
    "adaptive": [-0.25, 0, 0.25, 0.5, 0.75, 1.0],
    "region": [0.0, 0.25, 0.5, 0.75, 1.0],
    "joint": [0.25, 0.5, 1.0, 2.0, 4.0],
    "rank": [0.25, 0.5, 1.0, 2.0, 4.0],
}


@torch.inference_mode()
def infer(key, x, m):
    if key in ("fixed", "adaptive"):
        return x.numpy()
    model = restore(key)
    return torch.cat([model(v, u) for v, u in zip(x.split(128), m.split(128))]).numpy()


def tune(method, seq, truth):
    def quality(p):
        vals = [score(decode(s, method, p, 1), gt) for s, gt in zip(seq, truth)]
        return np.mean(vals, axis=0)[:3].mean()

    return max(GRID[method], key=quality)


def paired_ci(diff, rows):
    # Cluster bootstrap resamples source videos, preserving correlated queries.
    _, ids = np.unique([r["vid"].rsplit("_", 2)[0] for r in rows], return_inverse=True)
    count = np.bincount(ids)
    total = np.bincount(ids, weights=diff)
    picks = np.random.default_rng(2026).integers(len(count), size=(2000, len(count)))
    dist = total[picks].sum(1) / count[picks].sum(1)
    return [
        round(100 * v, 2) for v in [diff.mean(), *np.quantile(dist, [0.025, 0.975])]
    ]


def stats(values):
    return dict(zip(METRICS, (100 * np.mean(values, axis=0)).round(3).tolist()))


def main(seeds):
    torch.set_num_threads(4)
    rows, (_, dev, val), (x, m, _) = load()
    lengths = m.sum(1).tolist()
    vrows = [rows[i] for i in val]
    results = {}
    preds = {}
    values = {}
    groups = defaultdict(list)
    for method in GRID:
        keys = (
            [method]
            if method in ("fixed", "adaptive")
            else [f"{method}-{s}" for s in seeds]
        )
        for key in keys:
            raw = infer(key, x[dev], m[dev])
            clips = [s[: lengths[i]] for s, i in zip(raw, dev)]
            param = tune(method, clips, [rows[i]["relevant_windows"] for i in dev])
            raw = infer(key, x[val], m[val])
            windows = [decode(s[: lengths[i]], method, param) for s, i in zip(raw, val)]
            vals = np.array(
                [score(p, r["relevant_windows"]) for p, r in zip(windows, vrows)]
            )
            groups[method].append(vals)
            results[key] = {"param": param, **stats(vals)}
            preds[key] = windows
            values[key] = vals
            print(key, results[key], flush=True)
    report = {
        "runs": results,
        "mean": {},
        "std_across_seeds": {},
        "R1@0.5_paired_pp": {},
        "slices": {},
    }
    for name, arr in groups.items():
        report["mean"][name] = stats(np.mean(arr, axis=0))
        report["std_across_seeds"][name] = dict(
            zip(METRICS, (100 * np.mean(arr, axis=1).std(0)).round(3).tolist())
        )
    for a, b in (
        ("joint", "adaptive"),
        ("joint", "fixed"),
        ("joint", "region"),
        ("rank", "joint"),
    ):
        diff = np.mean(groups[a], 0)[:, 0] - np.mean(groups[b], 0)[:, 0]
        report["R1@0.5_paired_pp"][a + " minus " + b] = paired_ci(diff, vrows)
    durations = np.array([max(b - a for a, b in r["relevant_windows"]) for r in vrows])
    multi = np.array([len(r["relevant_windows"]) > 1 for r in vrows])
    for name, take in {
        "short": durations <= 10,
        "mid": (durations > 10) & (durations <= 30),
        "long": durations > 30,
        "multi": multi,
        "single": ~multi,
    }.items():
        report["slices"][name] = {
            "n": int(take.sum()),
            **{k: stats(np.mean(arr, 0)[take]) for k, arr in groups.items()},
        }
    Path("results/report.json").write_text(json.dumps(report, indent=2))
    with open("results/predictions.jsonl", "w", encoding="utf-8") as out:
        for i, r in enumerate(vrows):
            case = {
                k: r[k] for k in ("qid", "query", "vid", "relevant_windows", "duration")
            }
            case["predictions"] = {
                k: [[a, b, round(s, 4)] for a, b, s in v[i]] for k, v in preds.items()
            }
            case["iou"] = {k: round(v[i, 2], 4) for k, v in values.items()}
            print(json.dumps(case), file=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    main(p.parse_args().seeds)
