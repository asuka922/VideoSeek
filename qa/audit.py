"""Check saved trajectories, separate retrieval effects, and measure train/dev group stability.

No production weights, test predictions or split files are written by this script.
"""

import hashlib
import json
from collections import Counter

import numpy as np
import torch

from tools.check_evidence import paired_delta, ratio

from .fit import MODEL, OUT, dataset, fit, logs, predict
from .prepare import read, sources
from .signals import NAMES


def group_id(g):
    return int(hashlib.sha256(("cv-v1:" + g).encode()).hexdigest(), 16) % 5


def cross_fit():
    # Secondary stability check only. All hyperparameters fixed before these folds.
    # No sample from the primary test set is included, not even as a development group.
    a, b = dataset("train"), dataset("dev")
    rows = a[0] + b[0]
    x, mask = [torch.cat([a[i], b[i]]) for i in [1, 2]]
    assignment = np.array([group_id(r["group"]) for r in rows])
    summaries = []
    predictions = []

    def subset(sel):
        return [r for r, on in zip(rows, sel, strict=True) if on], x[sel], mask[sel]

    for held in range(5):
        tune = (held + 1) % 5
        learn = subset((assignment != held) & (assignment != tune))
        valid = subset(assignment == tune)
        check = subset(assignment == held)
        model = fit(learn, valid, 0)
        pred = predict(check[1], check[2], model).argmax(1).tolist()
        before = [r["base"] == r["gold"] for r in check[0]]
        after = [p == r["gold"] for p, r in zip(pred, check[0], strict=True)]
        summaries.append(
            {
                "fold": held,
                "train": len(learn[0]),
                "dev": len(valid[0]),
                "groups": len({r["group"] for r in check[0]}),
                "step": model["step"],
                "before": ratio(before),
                "after": ratio(after),
            }
        )
        predictions.extend(
            {
                "id": r["id"],
                "group": r["group"],
                "fold": held,
                "base": r["base"],
                "selected": p,
                "gold": r["gold"],
            }
            for p, r in zip(pred, check[0], strict=True)
        )
    assert len({r["id"] for r in predictions}) == len(rows)
    y = [r["selected"] == r["gold"] for r in predictions]
    z = [r["base"] == r["gold"] for r in predictions]
    (OUT / "cross-fit.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in predictions)
    )
    return {
        "folds": summaries,
        "before": ratio(z),
        "after": ratio(y),
        **paired_delta(y, z, [r["group"] for r in predictions]),
    }


def check_groups():
    sets = [read(s) for s in ("train", "dev", "test")]
    groups = [{x for r in rows for x in sources(r["video"])} for rows in sets]
    assert all(not a & b for i, a in enumerate(groups) for b in groups[i + 1 :])
    assert len({r["id"] for rows in sets for r in rows}) == sum(map(len, sets))

    # Report language-template overlap instead of dropping test examples post hoc.
    def template(r):
        return (r["q"].lower(), tuple(sorted(o.lower() for o in r["opts"])))

    known = set(map(template, sets[0] + sets[1]))
    return {
        "unique_sources": len(set.union(*groups)),
        "overlaps": 0,
        "test_repeated_text_ids": [r["id"] for r in sets[2] if template(r) in known],
    }


def inspect_results():
    report = json.loads((OUT / "report.json").read_bytes())
    assert report["model_sha256"] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    items = [json.loads(s) for s in (OUT / "replay.jsonl").read_bytes().splitlines()]
    lookup = {r["id"]: r for r in items}
    raw = logs("vlm", "train")
    errors = [x for x in read("train") if raw[x["id"]]["pick"] != x["gold"]]
    saved_errors = [
        json.loads(s) for s in (OUT / "failures-train.jsonl").read_bytes().splitlines()
    ]
    assert {r["id"] for r in errors} == {r["id"] for r in saved_errors}
    model = json.loads(MODEL.read_bytes())
    assert model["features"] == NAMES
    assert model["selected"]["dev_nll"] == min(
        m["dev_nll"] for m in [model["ce_only"], *model["candidates"]]
    )
    rows, x, mask = dataset("test")
    scores = predict(x, mask, model["selected"]).numpy()
    details = {}
    for j, r in enumerate(rows):
        saved = lookup[r["id"]]
        assert int(scores[j].argmax()) == saved["selected"]
        assert (
            saved["base"] == r["base"]
            and saved["gold"] == r["gold"]
            and saved["video"] == r["video"]
        )
        sel = saved["selected"]
        reference = r["base"] if sel != r["base"] else np.argsort(-scores[j])[1]
        parts = (x[j, sel] - x[j, reference]).numpy() * np.array(
            model["selected"]["coef"]
        )
        assert abs(parts.sum() - (scores[j, sel] - scores[j, reference])) < 1e-6
        details[r["id"]] = {
            "reference": int(reference),
            "margin": float(parts.sum()),
            "contributions": {
                k: round(float(v), 6) for k, v in zip(NAMES, parts, strict=True)
            },
        }
    (OUT / "attribution.json").write_text(json.dumps(details, indent=1))
    groups = [r["group"] for r in rows]
    routed = [json.loads(s) for s in (OUT / "gallery.jsonl").read_bytes().splitlines()]
    assert [r["id"] for r in rows] == [r["id"] for r in routed]

    def hit(r, route, answer):
        return r[route] == r["target"] and r[answer] == r["gold"]

    for r in routed:
        actual = lookup[r["id"]]
        assert actual["gold"] == r["gold"] and actual["video"] == r["target"]
        if r["target"] == r["after"]:
            assert r["selected"] == actual["selected"] and r["base"] == actual["base"]
    A, B, C = [
        [hit(r, k, m) for r in routed]
        for k, m in (("before", "original"), ("after", "base"), ("after", "selected"))
    ]
    table = {
        k: ratio(a)
        for k, a in zip(("before", "retrieval_only", "full"), (A, B, C), strict=True)
    }
    table.update(
        joint=paired_delta(C, A, groups),
        retrieval_effect=paired_delta(B, A, groups),
        verification_effect=paired_delta(C, B, groups),
    )
    splits = check_groups()
    unique = [r for r in items if r["id"] not in splits["test_repeated_text_ids"]]
    return {
        "split": splits,
        "unique_text_sensitivity": {
            k: ratio([r[k] == r["gold"] for r in unique]) for k in ("base", "selected")
        },
        "gallery": table,
        "training_errors": dict(Counter(e["task"] for e in errors)),
        "transitions": dict(Counter(e["transition"] for e in items)),
    }


def main():
    torch.set_num_threads(2)
    checks = inspect_results()
    checks["cv"] = cross_fit()
    (OUT / "audit.json").write_text(json.dumps(checks, indent=2))
    print(checks["gallery"], checks["cv"], flush=True)


if __name__ == "__main__":
    main()
