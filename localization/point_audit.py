"""Check whether video features improve temporal localization beyond question and position priors.

Train controls on exactly the same fit sources. Selection is by development loss.
The audit consumes labels only after temporal scores have been computed, with no answer generation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from localization import point, point_train
from qa.next_index import Bank
from qa.next_score import hit, paired, references
from videoseek.assets import sha

CONTROLS = ("position", "visual")
SEEDS = point_train.SEEDS


def columns(mode):
    ids = np.arange(point.N_FEATURES)
    # Relative time, distance from midpoint and time times a temporal word indicator.
    text_position = (ids == 15) | (ids == 16) | ((ids >= 17) & (ids % 2 == 1))
    if mode == "position":
        return text_position
    if mode == "visual":
        return ~text_position
    raise ValueError("unknown control")


def control(root, out, epochs=25):
    torch.set_num_threads(3)
    out.mkdir(parents=True, exist_ok=False)
    train, dev = (point_train.Dataset(root / split) for split in ("fit", "dev"))
    if train.sources & dev.sources:
        raise ValueError("overlapping sources")
    full = train.x, dev.x
    results = {}
    for mode in CONTROLS:
        here = out / mode
        here.mkdir()
        keep = torch.tensor(columns(mode))
        train.x = full[0] * keep
        dev.x = full[1] * keep
        results[mode] = [
            point_train.one(train, dev, here, "temporal", seed, epochs)
            for seed in SEEDS
        ]
    with (out / "controls.json").open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2)


def checkpoints(fit, controls):
    main = json.loads((fit / "selection.json").read_bytes())
    if main["candidate"] != "temporal-42.pt":
        raise ValueError(
            "this analysis requires the frozen temporal-42 deployment decision"
        )
    ablations = json.loads((controls / "controls.json").read_bytes())
    for name in (*point_train.KINDS, *CONTROLS):
        original = name in point_train.KINDS
        candidates = main["models"] if original else ablations[name]
        kind = name if original else "temporal"
        for seed in SEEDS:
            record = next(
                r for r in candidates if r["kind"] == kind and r["seed"] == seed
            )
            path = (fit if original else controls / name) / f"{kind}-{seed}.pt"
            if sha(path) != record["sha256"]:
                raise ValueError("control checkpoint changed")
            yield (
                f"{name}_{seed}",
                (point.restore(path), None if original else columns(name)),
            )


def eval_grid(bank, models):
    out = []
    for row, q in zip(bank.rows, bank.vectors, strict=True):
        key = row["video"]
        duration = bank.seconds[key]
        matrix = bank.features[key]
        grid = point.grid(len(matrix), duration)
        x = point.signals(matrix, q, row["question"], duration)
        scores = {"middle": -x[:, 16], "question": x[:, 0], "expanded": x[:, 3]}
        for name, (net, keep) in models.items():
            scores[name] = point.scores(net, x if keep is None else x * keep)
        # Intervention at test time only. Leave the question and reference windows fixed.
        rev = point.signals(matrix[::-1], q, row["question"], duration)
        scores["reversed"] = point.scores(models["temporal_42"][0], rev)
        out.append(
            {
                "id": row["id"],
                "source": key,
                "pts": {k: float(grid[np.argmax(v)]) for k, v in scores.items()},
            }
        )
    return out


def summarize(predictions, labels):
    rows = []
    for p, ref in zip(predictions, labels, strict=True):
        if p["id"] != ref["id"] or p["source"] != ref["video"]:
            raise ValueError("inconsistent temporal targets")
        row = {"group": ref["video"]}
        row.update({k: {"hit": hit(v, ref)} for k, v in p["pts"].items()})
        rows.append(row)
    names = list(predictions[0]["pts"])
    counts = {k: sum(v[k]["hit"] for v in rows) for k in names}
    return {
        "n": len(predictions),
        "groups": len({v["group"] for v in rows}),
        "top1": counts,
        "temporal_minus": {
            k: paired(rows, k, "temporal_42", "hit")
            for k in names
            if k != "temporal_42"
        },
    }


def evaluate(folder, fit, controls, output):
    torch.set_num_threads(1)
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists() or output.with_suffix(".metrics.json").exists():
        raise FileExistsError(output)
    scores = eval_grid(Bank(folder), dict(checkpoints(fit, controls)))
    with output.open("x", encoding="utf8") as out:
        for item in scores:
            print(json.dumps(item), file=out)
    results = summarize(scores, references(folder))
    with output.with_suffix(".metrics.json").open("x", encoding="utf8") as out:
        json.dump(results, out, indent=2, allow_nan=False)
    print(results["n"], results["top1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cmd = parser.add_subparsers(dest="stage", required=True)
    trainer = cmd.add_parser("train")
    trainer.add_argument("root", type=Path)
    trainer.add_argument("out", type=Path)
    evaluator = cmd.add_parser("audit")
    for name in ("folder", "fit", "controls", "output"):
        evaluator.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    (control if stage == "train" else evaluate)(**args)
