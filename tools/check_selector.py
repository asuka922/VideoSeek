"""Report-only evidence selection and fixed-first counterfactuals. No model selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from localization.decode import iou
from localization.selector import restore, with_prior
from localization.selector_train import arrays, compare, digest, lines, policies, top
from tools.check_evidence import paired_delta
from videoseek.rerank import score, weights


def historical():
    rank = {r["qid"]: r for r in lines("results/evidence/catalog.jsonl")}
    old = {}
    for row in lines("results/predictions.jsonl"):
        obj = rank[row["qid"]]
        assert obj["target"] == row["vid"]
        pos = obj["after"]
        a, b = [
            iou(p, row["relevant_windows"]) >= 0.5
            for p in row["predictions"]["joint-42"][:2]
        ]
        old[row["qid"]] = {
            "target": row["vid"],
            "video": pos == 1,
            "one": pos == 1 and a,
            "same": pos == 1 and (a or b),
            "switch": 1 <= pos <= 2 and a,
            "pool": 1 <= pos <= 3 and (a or b),
        }
    return old


def first_fixed(order):
    return np.stack(
        [
            np.zeros(len(order), dtype=int),
            np.where(order[:, 0] == 0, order[:, 1], order[:, 0]),
        ],
        1,
    )


def hit(labels, order, k):
    return np.take_along_axis(labels, order[:, :k], axis=1).any(1)


@torch.inference_mode()
def evaluate(root, dest):
    freeze = json.loads((root / "frozen.json").read_bytes())
    path = root / "selector.pt"
    if (
        digest(path) != freeze["model_sha256"]
        or digest(Path("models/joint-42.pt")) != freeze["localizer_sha256"]
    ):
        raise ValueError("Mismatch with the frozen configuration")
    pool = lines(root / "report" / "pool.jsonl")
    old = historical()
    assert {r["qid"] for r in pool} == set(old)
    assert all(r["target"] == old[r["qid"]]["target"] for r in pool)
    sources = [p["source"] for p in pool]
    data = arrays(root / "report", "cpu")
    x = data[0].numpy()
    y = data[-1].numpy()
    mask = data[3].numpy()
    net, _ = restore(path)
    logits, cover = net(*data[:4])
    values = with_prior(logits, data[0], net.prior).numpy()
    orders = policies(data)
    # File-only baseline reuses V1 coefficients applied to centered top-3 features.
    file_scores = score(x[:, :, 10:20], weights())
    for name, s in [
        ("file_only", file_scores),
        ("no_prior", logits.numpy()),
        ("selected", values),
    ]:
        orders[name] = top(np.where(mask, s, -np.inf))
    stats = compare(orders, y, sources, "selected")
    target = orders["selected"]
    gold = y >= 0.5
    result = hit(gold, target, 2)
    fixed = first_fixed(target)
    a1 = gold[:, 0]
    in_pool = gold.any(1)
    video = np.asarray(
        [
            row["choices"][idx][0] == row["target"]
            for row, idx in zip(pool, target[:, 0], strict=True)
        ]
    )
    compare_old = {}
    for name, flags in [
        ("video", video),
        ("one", hit(gold, target, 1)),
        ("same", result),
        ("switch", result),
        ("pool", in_pool),
    ]:
        original = [old[p["qid"]][name] for p in pool]
        compare_old[name] = dict(
            old=int(sum(original)),
            new=int(flags.sum()),
            **paired_delta(flags, original, sources),
        )
    probs = cover.sigmoid().numpy()
    summary = {
        "n": len(pool),
        "sources": len(set(sources)),
        "recall": json.loads((root / "report" / "meta.json").read_bytes())["recall"],
        "historical": compare_old,
        "controls": stats,
        "repeated_file": sum(
            p["choices"][i][0] == p["choices"][j][0]
            for (i, j), p in zip(target[:, :2], pool, strict=True)
        ),
        "brier": round(float(np.mean((probs - in_pool) ** 2)), 6),
        "constant_brier": round(float(in_pool.var()), 6),
        "selected_top1_changed": int((target[:, 0] != 0).sum()),
        "oracle_after_first": int((in_pool & ~a1).sum()),
    }
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "selector.jsonl").open("x", encoding="utf8") as f:
        for i, row in enumerate(pool):
            obj = {
                "qid": row["qid"],
                "source": row["source"],
                "selected": [row["choices"][j] for j in target[i] if mask[i, j]],
                "hit1": bool(gold[i, target[i, 0]]),
                "hit2": bool(result[i]),
                "fixed_first": bool(gold[i, fixed[i]].any()),
                "base": bool(gold[i, orders["switch"][i, :2]].any()),
                "pool": bool(in_pool[i]),
                "coverage": float(probs[i]),
                "v1": old[row["qid"]],
            }
            print(json.dumps(obj), file=f)
    (dest / "selector.json").write_text(json.dumps(summary, indent=2))
    print("V1 comparison", compare_old)
    print(
        "same pool",
        {k: (r["hits"], r["fixed_first"]["hits"]) for k, r in stats.items()},
    )
    print("change vs switch", stats["switch"]["two"])
    print("brier", summary["brier"], summary["constant_brier"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    evaluate(args.root, args.dest)
