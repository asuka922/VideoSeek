"""Cost-aware verifier comparison on train/dev only. Never overwrite the deployed model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .fit import MODEL, dataset, fit, predict
from .runtime import review_bound


def evaluate(data, model):
    rows, x, mask = data
    coef = np.array(model["coef"])
    full = predict(x, mask, model).argmax(1).tolist()
    decisions = []
    for row, features, valid, selected in zip(rows, x, mask, full, strict=True):
        d = review_bound(features[valid].numpy(), coef)
        if d["skip"] and d["candidate"] != selected:
            raise RuntimeError("Early exit changed the selected option")
        decisions.append({"id": row["id"], "selected": selected, **d})
    count = sum(d["skip"] for d in decisions)
    return {
        "questions": len(rows),
        "skipped": count,
        "calls": 2 * len(rows) - count,
        "rows": decisions,
    }


def train(folder):
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    baseline = json.loads(MODEL.read_bytes())["selected"]
    training, dev = dataset("train"), dataset("dev")
    for penalty in (0.0, 0.01, 0.05, 0.2):
        candidate = fit(training, dev, baseline["alpha"], review_penalty=penalty)
        if not penalty and not np.allclose(candidate["coef"], baseline["coef"]):
            raise ValueError("Could not reproduce deployed verifier")
        result = evaluate(dev, candidate)
        print(
            penalty,
            candidate["dev_correct"],
            candidate["dev_nll"],
            result["calls"],
            flush=True,
        )
        (folder / f"penalty-{penalty}.json").write_text(
            json.dumps({"penalty": penalty, "model": candidate, **result}, indent=2),
            encoding="utf8",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    train(p.parse_args().folder)
