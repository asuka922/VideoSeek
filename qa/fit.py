"""Train only on training trajectories. Select by dev NLL. No test set access here."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .cache import CACHE
from .prepare import read
from .signals import LOG_FLOOR, LOG_SCALE, NAMES, encode_phrases, make, phrases

OUT = Path("results/qa")
MODEL = Path("models/qa-verifier.json")


def logs(name, split):
    items = [
        json.loads(s) for s in (OUT / f"{name}-{split}.jsonl").read_bytes().splitlines()
    ]
    d = {x["id"]: x for x in items}
    assert len(items) == len(d)
    return d


def dataset(split):
    rows = read(split)
    first, second = [logs(name, split) for name in ["vlm", "dense"]]
    assert {x["id"] for x in rows} == first.keys() == second.keys()
    texts = encode_phrases([s for row in rows for s in phrases(row["q"], row["opts"])])
    x = np.zeros((len(rows), 4, len(NAMES)))
    mask = np.zeros((len(rows), 4), bool)
    clip = {}
    for j, r in enumerate(rows):
        vid = r["video"]
        if vid not in clip:
            with np.load(CACHE / (vid + ".npz")) as bank:
                clip[vid] = (bank["vec"], bank["flow"], bank["ts"])
        a, b = first[r["id"]], second[r["id"]]
        n = len(r["opts"])
        assert a["video"] == b["video"] == vid
        assert all(
            o["pick"] == np.argmax(o["logits"]) and len(o["logits"]) == n
            for o in (a, b)
        )
        x[j, :n] = make(r["q"], r["opts"], *clip[vid][:2], a, b, texts)
        mask[j, :n] = True
        r.update(
            base=a["pick"],
            dense=b["pick"],
            frames=a["frames"],
            review=clip[vid][2].round(3).tolist(),
            combined=int(np.argmax(np.array(a["logits"]) + np.array(b["logits"]))),
            confidence=float(np.exp(max(a["logits"]))),
        )
    return rows, torch.from_numpy(x), torch.from_numpy(mask)


def predict(x, mask, model):
    return (x @ torch.tensor(model["coef"], dtype=x.dtype)).masked_fill(~mask, -1e6)


def fit(train, dev, alpha, with_flow=True, *, review_penalty=0.0):
    rows, x, mask = train
    vr, v, valid = dev
    y = torch.tensor([r["gold"] for r in rows])
    gold = torch.tensor([r["gold"] for r in vr])
    wrong = torch.tensor([r["base"] for r in rows])
    missed = wrong != y
    indices = torch.arange(len(y))
    w = torch.zeros(x.shape[-1], dtype=x.dtype, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.035)
    best = None
    for step in range(400):
        opt.zero_grad()
        scores = (x @ w).masked_fill(~mask, -1e6)
        # Actual baseline errors are hard negatives. Keep CE on every example to limit regressions.
        gap = scores[indices, wrong] - scores[indices, y]
        hard = F.softplus(gap[missed] + 0.3).mean()
        loss = F.cross_entropy(scores, y) + alpha * hard + 0.002 * w.square().sum()
        if review_penalty:
            # Limit worst-case score movement of the expensive second pass.
            radius = (-LOG_FLOOR / LOG_SCALE) * w[NAMES.index("second_logit")].abs()
            radius = radius + w[NAMES.index("second_vote")].abs()
            loss = loss + review_penalty * radius.square()
        loss.backward()
        if not with_flow:
            w.grad[9:] = 0.0
        opt.step()
        with torch.no_grad():
            val = (v @ w).masked_fill(~valid, -1e6)
            nll = F.cross_entropy(val, gold).item()
            if best is None or nll < best["dev_nll"]:
                best = {
                    "alpha": alpha,
                    "step": step + 1,
                    "dev_nll": nll,
                    "dev_correct": int((val.argmax(1) == gold).sum()),
                    "coef": w.tolist(),
                    "use_motion": with_flow,
                }
    return best


def main():
    torch.set_num_threads(2)
    train = dataset("train")
    dev = dataset("dev")
    base = fit(train, dev, 0)
    candidates = [fit(train, dev, a) for a in (0.05, 0.15, 0.35)]
    hard = min(candidates, key=lambda r: r["dev_nll"])
    selected = min([base, hard], key=lambda r: r["dev_nll"])
    ablated = fit(train, dev, selected["alpha"], False)
    errors = [r for r in train[0] if r["base"] != r["gold"]]
    (OUT / "failures-train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in errors),
        encoding="utf8",
    )
    full = {
        "features": NAMES,
        "selected": selected,
        "ce_only": base,
        "hard": hard,
        "no_motion": ablated,
        "candidates": candidates,
        "train": len(train[0]),
        "dev": len(dev[0]),
        "failures": len(errors),
        "overconfident": sum(r["confidence"] > 0.9 for r in errors),
        "selection": "min dev NLL including alpha=0; hard is best nonzero weight",
        "manifest_sha256": hashlib.sha256(
            (OUT / "split.json").read_bytes()
        ).hexdigest(),
    }
    MODEL.write_text(json.dumps(full, indent=2), encoding="utf8")
    print({k: full[k] for k in ("train", "dev", "failures", "overconfident")})
    for item in [base, *candidates, ablated]:
        print(
            item["alpha"],
            item["step"],
            item["use_motion"],
            item["dev_nll"],
            item["dev_correct"],
        )


if __name__ == "__main__":
    main()
