"""Dev-only calibration of the balance between the selector and the retrieval score."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from localization.selector import restore, with_prior
from localization.selector_train import (
    ARCHS,
    SEEDS,
    arrays,
    compare,
    digest,
    lines,
    metrics,
    policies,
    top,
)

PRIORS = (0.0, 0.25, 0.5, 1.0)


def choose(grid, baseline):
    """Avoid first-hit regressions. Prefer the simpler head if within 3 queries at @2."""
    viable = [
        row
        for row in grid
        if row["one"] >= baseline["1"] and row["two"] >= baseline["2"]
    ]
    if not viable:
        raise ValueError("No calibrated checkpoint retained both control endpoints")
    best = max(v["two"] for v in viable)
    return min(
        (v for v in viable if v["two"] >= best - 3),
        key=lambda v: (ARCHS.index(v["kind"]), -v["two"], -v["one"], v["alpha"]),
    )


@torch.no_grad()
def freeze(root):
    stage = json.loads((root / "selected.json").read_bytes())
    if (root / "frozen.json").exists() or (root / "report").exists():
        raise ValueError("Use a fresh output folder. Selection already frozen.")
    if digest(Path("models/joint-42.pt")) != stage["localizer_sha256"]:
        raise ValueError("Localizer changed after training")
    data = arrays(root / "dev", "cpu")
    y = data[-1].numpy()
    groups = [row["source"] for row in lines(root / "dev" / "pool.jsonl")]
    orders = policies(data)
    grid = []
    for kind in ARCHS:
        variants = []
        for seed in SEEDS:
            name = f"{kind}-{seed}"
            path = root / "checkpoints" / (name + ".pt")
            if digest(path) != stage["runs"][name]["sha256"]:
                raise ValueError("Checkpoint mismatch")
            net, _ = restore(path)
            variants.append(net(*data[:4])[0])
        for a in PRIORS:
            names = [f"{kind}-{seed}+{a}" for seed in SEEDS]
            for scores, name in zip(variants, names, strict=True):
                orders[name] = top(with_prior(scores, data[0], a).numpy())
            results = [metrics(orders[name], y) for name in names]
            grid.append(
                {
                    "kind": kind,
                    "alpha": a,
                    "one": float(np.mean([r["1"] for r in results])),
                    "two": float(np.mean([r["2"] for r in results])),
                    "runs": results,
                }
            )
    winner = choose(grid, metrics(orders["switch"], y))
    name = f"{winner['kind']}-{SEEDS[0]}"
    key = f"{name}+{winner['alpha']}"
    table = compare(
        {k: orders[k] for k in ("same", "switch", "normalized", key)}, y, groups, key
    )
    state = torch.load(
        root / "checkpoints" / (name + ".pt"), map_location="cpu", weights_only=True
    )
    state.update(prior=winner["alpha"], localizer_sha256=stage["localizer_sha256"])
    torch.save(state, root / "selector.pt")
    record = {
        "architecture": name,
        "prior": winner["alpha"],
        "grid": grid,
        "dev": table,
        "model_sha256": digest(root / "selector.pt"),
        "localizer_sha256": stage["localizer_sha256"],
    }
    (root / "frozen.json").write_text(json.dumps(record, indent=2))
    for v in grid:
        print(v["kind"], v["alpha"], round(v["one"], 2), round(v["two"], 2))
    print("frozen", key, table[key]["hits"], table["switch"]["two"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(2)
    freeze(p.parse_args().root)
