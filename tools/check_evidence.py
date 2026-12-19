"""Offline downstream checks. No changes to trained weights, data splits or serving policy."""

import json
from pathlib import Path

import numpy as np
import torch

from localization.decode import decode, iou
from localization.evaluate import infer
from localization.review_policy import budget
from localization.train import load
from sft.protocol import parse, validate
from videoseek.features import unit
from videoseek.video import localizer, search

OUT = Path("results/evidence")
SEED = 2026


def lines(path):
    return [json.loads(x) for x in Path(path).read_bytes().splitlines()]


def ratio(a):
    return {"hits": int(sum(a)), "total": len(a), "pct": round(100 * np.mean(a), 3)}


def paired_delta(a, b, groups):
    """Paired source bootstrap of query-average difference in percentage points."""
    _, idx = np.unique(groups, return_inverse=True)
    d = np.asarray(a, float) - np.asarray(b, float)
    count = np.bincount(idx)
    sums = np.bincount(idx, weights=d)
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(50):
        ids = rng.integers(len(count), size=(100, len(count)))
        estimates.extend(sums[ids].sum(1) / count[ids].sum(1))
    return {
        "delta_pp": round(100 * d.mean(), 3),
        "cluster_ci95_pp": np.round(
            100 * np.quantile(estimates, [0.025, 0.975]), 3
        ).tolist(),
        "improved": int((d > 0).sum()),
        "regressed": int((d < 0).sum()),
    }


def choose(score, keys, k):
    """Offline comparator with exactly k expansions. Smaller score first, tie by qid."""
    return set(np.lexsort((np.asarray(keys), score))[:k].tolist())


def compare_budget():
    rows, (_, _, val), (x, mask, _) = load()
    raw = infer("joint-42", x[val], mask[val])
    weight = json.loads(Path("results/report.json").read_bytes())["runs"]["joint-42"][
        "param"
    ]
    records = []
    for logits, i in zip(raw, val, strict=True):
        r = rows[i]
        seq = decode(logits[: int(mask[i].sum())], "joint", weight)
        for s in seq:
            s[2] = round(s[2], 3)
        assert len(seq) >= 3
        flags = [iou(w, r["relevant_windows"]) >= 0.5 for w in seq[:3]]
        records.append(
            {
                "qid": r["qid"],
                "source": r["vid"].rsplit("_", 2)[0],
                "s1": seq[0][2],
                "margin": round(seq[0][2] - seq[1][2], 3),
                "mlp": budget(seq) == 3,
                "top1": flags[0],
                "top3": any(flags),
            }
        )
    k = sum(r["mlp"] for r in records)
    for rule in ("s1", "margin"):
        selected = choose([r[rule] for r in records], [r["qid"] for r in records], k)
        for i, r in enumerate(records):
            r["expand_" + rule] = i in selected
    hits = {
        key: [r["top3"] if r[flag] else r["top1"] for r in records]
        for key, flag in [
            ("mlp", "mlp"),
            ("low_score", "expand_s1"),
            ("small_margin", "expand_margin"),
        ]
    }
    groups = [r["source"] for r in records]
    out = {
        "sources": len(set(groups)),
        "expanded": k,
        "windows": len(records) + 2 * k,
        "top1": ratio([r["top1"] for r in records]),
        "top3": ratio([r["top3"] for r in records]),
        "equal_budget": {key: ratio(v) for key, v in hits.items()},
        "mlp_minus": {
            key: paired_delta(hits["mlp"], v, groups)
            for key, v in hits.items()
            if key != "mlp"
        },
    }
    return out, records


def planner_query(raw):
    call = parse(raw)
    if validate(call) and call["name"] == "search":
        return call["arguments"]["query"].strip()
    return None


def compare_queries():
    """Use only logged first actions. Never supply saved search observations or target queries to planners."""
    tests = [
        x
        for x in lines("data/trajectories/test.jsonl")
        if x.get("origin") == "QVHighlights"
    ]
    val = {r["qid"]: r for r in lines("data/val.jsonl")}
    logs = {
        tag: {
            r["qid"]: r
            for r in lines(f"results/sft/{tag}.jsonl")
            if r.get("qid") is not None
        }
        for tag in ["base", "fewshot", "sft"]
    }
    model, param = localizer()
    groups = [r["source"] for r in tests]
    assert len(set(groups)) == len(tests)
    cases = []
    with np.load("data/video.npz") as bank:
        for row in tests:
            qid = row["qid"]
            ref = val[qid]
            assert ref["vid"] == row["vid"]
            matrix = unit(bank[ref["vid"]])
            queries = {"verbatim": row["question"]}
            for tag, log in logs.items():
                assert row["question"] == log[qid]["question"]
                queries[tag] = planner_query(log[qid]["steps"][0]["raw"])
            queries["reference"] = ref["query"].strip()
            cache = {}
            results = {}
            for key, q in queries.items():
                if q not in cache:
                    try:
                        cache[q] = (
                            search(matrix, q, model, param, ref["duration"])["spans"]
                            if q
                            else []
                        )
                    except ValueError as exc:
                        if "CLIP query exceeds" not in str(exc):
                            raise
                        cache[q] = []
                spans = cache[q]
                n = budget(spans) if spans else 0
                quality = [iou(span, ref["relevant_windows"]) for span in spans]
                results[key] = {
                    "query": q,
                    "spans": spans[:n],
                    "n": n,
                    "executed": bool(spans),
                    "hit1": bool(spans) and quality[0] >= 0.5,
                    "covered": any(v >= 0.5 for v in quality[:n]),
                }
            cases.append(
                {
                    "qid": qid,
                    "source": row["source"],
                    "truth": ref["relevant_windows"],
                    "runs": results,
                }
            )
    scores = {
        k: {
            metric: [c["runs"][k][metric] for c in cases]
            for metric in ["executed", "hit1", "covered"]
        }
        for k in cases[0]["runs"]
    }
    summary = {
        k: {
            **{m: ratio(a) for m, a in metrics.items()},
            "windows": sum(c["runs"][k]["n"] for c in cases),
        }
        for k, metrics in scores.items()
    }
    delta = {
        k: paired_delta(scores["sft"]["hit1"], scores[k]["hit1"], groups)
        for k in ("fewshot", "verbatim")
    }
    return {"by_input": summary, "sft_minus_hit1": delta}, cases


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, fn in [("budget", compare_budget), ("retrieval", compare_queries)]:
        summary, cases = fn()
        (OUT / f"{name}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf8"
        )
        (OUT / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cases),
            encoding="utf8",
        )
        print(name, summary, flush=True)


if __name__ == "__main__":
    main()
