"""Post-hoc sensitivity test. Freeze all weights and zero the boundary score."""

import json
from pathlib import Path

import numpy as np
import torch

from localization.decode import decode, score
from localization.evaluate import infer, paired_ci, stats
from localization.train import load


def main():
    torch.set_num_threads(4)
    rows, (_, _, val), (x, mask, _) = load()
    report = json.loads(Path("results/report.json").read_text())
    queries = [rows[i] for i in val]
    results = []
    for seed in [42, 123, 2026]:
        key = f"joint-{seed}"
        logits = infer(key, x[val], mask[val])
        lengths = mask[val].sum(1).tolist()
        pair = []
        for p in [0, report["runs"][key]["param"]]:
            values = np.array(
                [
                    score(decode(z[:n], "joint", p), r["relevant_windows"])
                    for z, n, r in zip(logits, lengths, queries)
                ]
            )
            pair.append(values)
        assert stats(pair[1])["R1@0.5"] == report["runs"][key]["R1@0.5"]
        results.append(pair)
    off, on = np.mean(results, 0)
    out = {
        "boundary_off": stats(off),
        "boundary_on": stats(on),
        "delta_pp": {
            k: paired_ci(on[:, i] - off[:, i], queries) for i, k in enumerate(stats(on))
        },
    }
    print(out)
    Path("results/boundary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
