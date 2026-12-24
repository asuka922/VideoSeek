"""Train upstream localizers for out-of-fold moment proposals. Never overwrite production."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from localization.train import fit, split_rows
from videoseek.features import records

FOLDS = 3


def source(row):
    return row["vid"].rsplit("_", 2)[0]


def fold(row):
    return (
        int(hashlib.sha256(("selector:" + source(row)).encode()).hexdigest()[:8], 16)
        % FOLDS
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    rows = records("train")
    train, dev, _ = split_rows(rows)
    groups = np.array([fold(rows[i]) for i in train])
    with np.load("data/signals.npz") as f:
        assert f["ids"][: len(rows)].tolist() == [r["qid"] for r in rows]
        data = tuple(torch.from_numpy(f[k][: len(rows)]) for k in ("x", "mask", "y"))
    dest = args.root / "folds"
    dest.mkdir(exist_ok=False, parents=True)
    stats = []
    for idx in range(FOLDS):
        learn, held = train[groups != idx], train[groups == idx]
        assert not {source(rows[i]) for i in learn} & {source(rows[i]) for i in held}
        fit("joint", 42, 12, (learn, dev, held), data, output=dest / str(idx))
        stats.append(
            {
                "fold": idx,
                "fit": len(learn),
                "propose": len(held),
                "dev": len(dev),
                "held_qids": [rows[i]["qid"] for i in held],
            }
        )
    (dest / "split.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    main()
