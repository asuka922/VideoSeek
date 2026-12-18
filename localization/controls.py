"""Contrastive checks. No parameter selection or fitting here."""

import json
from pathlib import Path

import numpy as np
import torch

from localization.decode import decode, score
from localization.evaluate import infer, paired_ci, stats
from localization.signals import signals
from videoseek.features import records, unit
from videoseek.video import LIB, localizer, search


def run():
    rows = records("val")
    with np.load("data/text.npz") as t:
        queries = dict(zip(t["ids"], t["vectors"]))
    idx = np.random.default_rng(2026).permutation(len(rows))
    for offset in range(1, len(rows)):
        alt = np.roll(idx, offset)[np.argsort(idx)]
        if all(r["vid"][:11] != rows[j]["vid"][:11] for r, j in zip(rows, alt)):
            break
    else:
        raise ValueError("Cannot derange source ids")
    mat = np.zeros((len(rows), 75, 14), np.float32)
    valid = np.zeros(mat.shape[:2], bool)
    with np.load("data/video.npz") as bank:
        for i, (row, j) in enumerate(zip(rows, alt)):
            video = unit(bank[row["vid"]])
            mat[i, : len(video)] = signals(video, queries[rows[j]["qid"]])
            valid[i, : len(video)] = True
        demo = unit(bank["RoripwjYFp8_60.0_210.0"])
    model, param = localizer()
    shuffled = infer("joint-42", torch.from_numpy(mat), torch.from_numpy(valid))
    swapped = np.array(
        [
            score(decode(seq[: mask.sum()], "joint", param), r["relevant_windows"])
            for seq, mask, r in zip(shuffled, valid, rows)
        ]
    )
    cases = [
        json.loads(line)
        for line in Path("results/predictions.jsonl").read_text().splitlines()
    ]
    assert [r["qid"] for r in rows] == [c["qid"] for c in cases]
    real = np.array(
        [score(c["predictions"]["joint-42"], c["relevant_windows"]) for c in cases]
    )
    check = {
        "original": stats(real),
        "shuffled": stats(swapped),
        "delta_R1@0.5_pp": paired_ci(real[:, 0] - swapped[:, 0], rows),
    }
    entry = next(
        json.loads(p.read_text(encoding="utf-8"))
        for p in LIB.glob("*.json")
        if p.stem.startswith("e847dbe79219afc6")
    )
    matrix = np.load(LIB / (entry["id"] + ".npy"))
    query = records("demo")[0]["query"]
    out = search(matrix, query, model, param, entry["duration"])
    times = [
        search(matrix, r["query"], model, param, entry["duration"])["ms"]
        for r in rows[:100]
    ]
    check["demo"] = {
        "query": query,
        "predicted": out["spans"],
        "ground_truth": records("demo")[0]["relevant_windows"],
        "mean_feature_cosine_with_offline": float(
            np.mean(np.sum(matrix * demo, axis=1))
        ),
        "warm_100_query_ms_p50_p95": np.percentile(times, [50, 95]).round(2).tolist(),
    }
    Path("results/controls.json").write_text(json.dumps(check, indent=2))
    print(check)


if __name__ == "__main__":
    run()
