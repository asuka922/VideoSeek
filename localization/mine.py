"""Make independent query pools without gold injection. Build the report split only after selection."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from localization.decode import iou
from localization.folds import FOLDS, fold, source
from localization.network import Localizer
from localization.selector import FILES, SLOTS, describe, dual_index, pack
from localization.train import split_rows
from videoseek.catalog import benchmark
from videoseek.features import records, unit
from videoseek.video import localizer, search


def read_fold(root, n):
    net = Localizer()
    net.load_state_dict(
        torch.load(
            root / "folds" / str(n) / "joint-42.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    return net.eval()


def retrieve(index, queries, centroids, targets):
    """Batch version of the same two-scale recall. GPU dot products, stable CPU order."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qs = torch.from_numpy(np.vstack([queries, queries - 0.5 * centroids])).to(device)
    scores = []
    for catalog in index:
        mat = torch.from_numpy(catalog.vectors).to(device)
        blocks = [
            np.maximum.reduceat((q @ mat.T).cpu().numpy(), catalog.offsets, axis=1)
            for q in qs.split(64)
        ]
        scores.append(np.vstack(blocks))
        del mat
    a, ac = np.split(scores[0], 2)
    b, bc = np.split(scores[1], 2)
    summary = {}
    for name, x in [
        ("ten", a),
        ("dual", (a + b) * 0.5),
        ("centered_ten", ac),
        ("centered_dual", (ac + bc) * 0.5),
    ]:
        ranks = np.argsort(-x, kind="stable", axis=1)[:, :10]
        stats = {
            k: int(np.sum(ranks[:, :k] == targets[:, None])) for k in (1, 3, 5, 10)
        }
        summary[name] = stats
        del ranks
    fused = (ac + bc) * 0.5
    top = np.argsort(-fused, kind="stable", axis=1)[:, :10]
    return top, np.take_along_axis(fused, top, axis=1), summary


def build(root, split):
    started = time.perf_counter()
    train_rows = records("train")
    tr, dv, _ = split_rows(train_rows)
    if split == "report":
        rows = records("val")
        assert not set(map(source, rows)) & set(map(source, train_rows))
        b = benchmark()
        bank = {k: b.read(k) for k in b.positions}
    else:
        rows = [train_rows[i] for i in (tr if split == "train" else dv)]
        with np.load("data/video.npz") as store:
            bank = {k: unit(store[k]) for k in dict.fromkeys(r["vid"] for r in rows)}
    with np.load("data/text.npz") as v:
        enc = dict(zip(v["ids"], v["vectors"]))
    queries = np.stack([enc[r["qid"]] for r in rows])
    full_mean = np.mean([enc[train_rows[i]["qid"]] for i in tr], axis=0)
    models = {}
    fixed, param = localizer()
    if fixed is None:
        raise FileNotFoundError("Train models/joint-42.pt before mining candidates")
    by_fold = np.zeros(len(rows), dtype=int)
    means = [full_mean]
    if split == "train":
        by_fold = np.array([fold(r) for r in rows])
        means = [queries[by_fold != i].mean(0) for i in range(FOLDS)]
        models = {i: read_fold(root, i) for i in range(FOLDS)}
    centroids = np.array(means)[by_fold]
    index = dual_index(bank)
    keys = list(bank)
    positions = {k: i for i, k in enumerate(keys)}
    target = np.array([positions[r["vid"]] for r in rows])
    top, score, recall = retrieve(index, queries, centroids, target)
    print(
        split, "queries", len(rows), "videos", len(keys), "recall", recall, flush=True
    )
    dest = root / split
    dest.mkdir(parents=True, exist_ok=False)
    arrays = {}
    with (dest / "pool.jsonl").open("x", encoding="utf8") as f:
        for j, r in enumerate(rows):
            text = queries[j]
            desc, choices, overlaps = [], [], []
            for idx, sim in zip(top[j, :FILES], score[j, :FILES], strict=True):
                key = keys[int(idx)]
                matrix = bank[key]
                result = search(
                    matrix,
                    "",
                    models.get(by_fold[j], fixed),
                    param,
                    len(matrix) * 2,
                    text=text,
                )
                spans = result["spans"]
                feats = describe(
                    matrix, text, centroids[j], sim, spans, result["relevance"]
                )
                desc.extend(feats)
                for a, b, _ in spans[: len(feats)]:
                    # Supervision is added after retrieval and localization.
                    overlaps.append(
                        iou([a, b], r["relevant_windows"]) if key == r["vid"] else 0.0
                    )
                    choices.append([key, a, b])
            static, seq, interaction, keep = pack(desc)
            y = np.array(overlaps + [0.0] * (SLOTS - len(overlaps)), dtype="f")
            for name, x in (
                ("static", static),
                ("seq", seq),
                ("interaction", interaction.astype("f2")),
                ("keep", keep),
                ("iou", y),
            ):
                if name not in arrays:
                    arrays[name] = np.lib.format.open_memmap(
                        dest / (name + ".npy"),
                        mode="w+",
                        dtype=x.dtype,
                        shape=(len(rows), *x.shape),
                    )
                arrays[name][j] = x
            print(
                json.dumps(
                    {
                        "qid": r["qid"],
                        "source": source(r),
                        "target": r["vid"],
                        "choices": choices,
                        "top10": [keys[i] for i in top[j]],
                    }
                ),
                file=f,
            )
            if j % 500 == 0:
                print(j, round(time.perf_counter() - started, 1), flush=True)
    for x in arrays.values():
        x.flush()
    stats = {
        "n": len(rows),
        "videos": len(keys),
        "recall": recall,
        "hit_pool": int((arrays["iou"].max(1) >= 0.5).sum()),
        "positive_windows": int((arrays["iou"] >= 0.5).sum()),
        "seconds": round(time.perf_counter() - started, 2),
    }
    if split == "train":
        np.save(root / "centroid.npy", full_mean)
    (dest / "meta.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["train", "dev", "report"])
    args = p.parse_args()
    if args.split == "report" and not (args.root / "frozen.json").exists():
        p.error("Freeze a development selection first")
    torch.set_num_threads(2)
    build(args.root, args.split)


if __name__ == "__main__":
    main()
