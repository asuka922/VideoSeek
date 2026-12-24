"""Score NExT-GQA on a strict cited-frame proxy; not the official segment-based task."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from qa.next_infer import lines
from videoseek.assets import sha


def hit(t, label):
    return t is not None and any(a <= t <= b for a, b in label["windows"])


def measure(source, looks, label):
    same = source == label["video"]
    frames = []
    for view in looks:
        points = view["frames"]
        if len(points) not in (0, 3, 6) or not all(
            math.isfinite(p) and p >= 0 for p in points
        ):
            raise ValueError("invalid visual budget")
        frames.extend(points)
        if len(frames) > 6 or (points and view["usage"]["visual_calls"] != 1):
            raise ValueError("evaluation exceeded the visual budget")
        if view["cite"] is not None and view["cite"] not in frames:
            raise ValueError("unseen citation")
    final = looks[-1]
    direct = final["choice"] in label.get("equivalent", [label["gold"]])
    covered = same and any(hit(t, label) for t in frames)
    cited = same and hit(final["cite"], label)
    return {
        "source": same,
        "answer": direct,
        "source_answer": same and direct,
        "coverage": covered,
        "cited": cited,
        "joint": direct and cited,
        "any_joint": direct and covered,
        "unseen": not covered,
        "read_error": covered and not direct,
        "citation_error": covered and direct and not cited,
        "invalid": final["choice"] not in list("ABCDE"),
        "incomplete": any(v["choice"] is None for v in looks),
    }


def summarize(rows):
    rows = list(rows)
    out = Counter()
    for row in rows:
        out.update(row)
    return {"n": len(rows), **dict(out)}


def paired(data, left, right, key="joint"):
    deltas = defaultdict(list)
    gains = losses = 0
    for row in data:
        a, b = int(row[left][key]), int(row[right][key])
        deltas[row["group"]].append(b - a)
        gains += b > a
        losses += a > b
    n = len(data)
    groups = len(deltas)
    nums = np.array([sum(v) for v in deltas.values()])
    counts = np.array([len(v) for v in deltas.values()])
    samples = np.random.default_rng(2026).integers(0, groups, size=(5000, groups))
    changes = 100 * nums[samples].sum(1) / counts[samples].sum(1)
    return {
        "n": n,
        "groups": groups,
        "improved": gains,
        "regressed": losses,
        "delta_pp": round((gains - losses) * 100 / n, 3),
        "ci95": np.quantile(changes, [0.025, 0.975]).round(3).tolist(),
    }


def report(preds, labels):
    if (
        len(labels) != len(preds)
        or len({p["id"] for p in preds}) != len(preds)
        or not preds
    ):
        raise ValueError("expected one prediction per reference")
    by_id = {r["id"]: r for r in labels}
    if len(by_id) != len(preds):
        raise ValueError("repeated reference")
    methods = list(preds[0]["outputs"])
    results = []
    costs = {k: Counter() for k in methods}
    directions = Counter()
    changed = first_equal = 0
    actual = set()
    calls = {}
    for item in preds:
        target = by_id[item["id"]]
        out = item["outputs"]
        if set(out) != set(methods):
            raise ValueError("incomplete policy run")
        row = {"id": item["id"], "group": target["video"], "type": target["kind"]}
        for name, looks in out.items():
            row[name] = measure(item["source"], looks, target)
            for view in looks:
                usage = view["usage"]
                costs[name].update(
                    {
                        k: usage[k]
                        for k in (
                            "visual_calls",
                            "text_calls",
                            "ms",
                            "prompt_tokens",
                            "completion_tokens",
                        )
                    }
                )
                costs[name].update(
                    {"frames": len(view["frames"]), "pixels": usage.get("pixels", 0)}
                )
                calls[usage["request"]] = usage
                if not usage["disk_reuse"]:
                    actual.add(usage["request"])
        if "active" in out and "uniform" in out:
            first_equal += (
                out["active"][0]["usage"]["request"]
                == out["uniform"][0]["usage"]["request"]
            )
            changed += out["active"][-1]["frames"] != out["uniform"][-1]["frames"]
            directions[out["active"][0]["need"]] += 1
        results.append(row)
    summary = {
        "questions": len(preds),
        "equivalent_choices": sum("equivalent" in r for r in labels),
        "clipped_references": sum("raw_windows" in r for r in labels),
        "sources": len({r["group"] for r in results}),
        "actual_calls": len(actual),
        "unique_requests": len(calls),
        "same_first": first_equal,
        "changed_second": changed,
        "directions": dict(directions),
        "policies": {},
        "comparisons": {},
    }
    for name in methods:
        values = [r[name] for r in results]
        aggregate = summarize(values)
        aggregate["cost"] = dict(costs[name])
        aggregate["cost"]["ms"] = round(aggregate["cost"]["ms"], 1)
        aggregate["by_type"] = {
            kind: summarize(r[name] for r in results if r["type"] == kind)
            for kind in sorted({r["type"] for r in results})
        }
        summary["policies"][name] = aggregate
    for i, left in enumerate(methods):
        for right in methods[i + 1 :]:
            tags = (
                ("answer",)
                if left == "text"
                else ("answer", "joint", "cited", "coverage")
            )
            summary["comparisons"][left + "_" + right] = {
                key: paired(results, left, right, key) for key in tags
            }
    return summary, results


def references(folder):
    """Load the scorer-only side of the manifest after prediction."""
    signature = json.loads((folder / "manifest.json").read_bytes())
    path = folder / "labels.jsonl"
    if sha(path) != signature["labels"]:
        raise ValueError("mismatched labels")
    labels = lines(path)
    if len(labels) != signature["questions"]:
        raise ValueError("incomplete labels")
    return labels


def score(folder, predictions):
    summary, rows = report(lines(predictions), references(folder))
    with predictions.with_suffix(".metrics.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    with predictions.with_suffix(".scores.jsonl").open("x", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    print({k: v for k, v in summary.items() if k not in ("policies", "comparisons")})
    for name, metrics in summary["policies"].items():
        print(name, {k: v for k, v in metrics.items() if k != "by_type"})
    if "uniform_active" in summary["comparisons"]:
        print("active vs fixed", summary["comparisons"]["uniform_active"]["joint"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    score(**vars(parser.parse_args()))
