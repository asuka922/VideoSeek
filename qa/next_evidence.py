"""Counterfactual frame attribution at fixed predictions. No new answer generation."""

import argparse
import json
from pathlib import Path

from localization import point
from qa.next_index import Bank
from qa.next_infer import lines
from qa.next_score import paired, references, report


def alternatives(looks, seconds, features, net):
    frames = [t for v in looks for t in v["frames"]]
    if not frames:
        raise ValueError("attribution requires actual observations")
    criteria = {
        "middle": -features[:, 16],
        "question": features[:, 0],
        "expanded": features[:, 3],
    }
    if net is not None:
        criteria["trained"] = point.scores(net, features)
    candidates = {"reader": looks}
    for tag, scores in criteria.items():
        t = point.evidence(scores, seconds, frames) if looks[-1]["choice"] else None
        # Do not change the reader's option or silently present an attributed
        # citation as the reader's own choice.
        candidates[tag] = [
            *looks[:-1],
            {
                **looks[-1],
                "cite": t,
                "reader_cite": looks[-1]["cite"],
                "frame": None,
                "attribution": tag,
            },
        ]
    return candidates


def attribute(bank, preds, policy, net):
    output = []
    for row, pred, query in zip(bank.rows, preds, bank.vectors, strict=True):
        if row["id"] != pred["id"]:
            raise ValueError("IDs out of order")
        k = pred["source"]
        x = point.signals(bank.features[k], query, row["question"], bank.seconds[k])
        methods = alternatives(pred["outputs"][policy], bank.seconds[k], x, net)
        output.append({"id": pred["id"], "source": k, "outputs": methods})
    return output


def compare(rows, policies):
    """Change the sampler under the SAME attribution rule. Resample entire sources."""
    result = {}
    for i, a in enumerate(policies):
        for b in policies[i + 1 :]:
            result[a + "_" + b] = {
                tag: {
                    metric: paired(
                        [
                            {"group": row["group"], a: row[a][tag], b: row[b][tag]}
                            for row in rows
                        ],
                        a,
                        b,
                        metric,
                    )
                    for metric in ("joint", "cited", "coverage", "source_answer")
                }
                for tag in rows[0][a]
            }
    return result


def collect(bank, preds, labels, net):
    if not preds or any(set(p["outputs"]) != set(preds[0]["outputs"]) for p in preds):
        raise ValueError("incomplete policies")
    report_data = {}
    by_question = [{"id": p["id"], "source": p["source"]} for p in preds]
    for policy in preds[0]["outputs"]:
        if policy == "text":
            continue
        methods = attribute(bank, preds, policy, net)
        scores, items = report(methods, labels)
        for entry, row in zip(by_question, items, strict=True):
            if entry["id"] != row["id"]:
                raise ValueError("inconsistent predictions")
            entry["group"] = row["group"]
            entry["type"] = row["type"]
            entry[policy] = {tag: row[tag] for tag in scores["policies"]}
        scores["actual_calls"] = 0
        scores["replayed_requests"] = scores["unique_requests"]
        report_data[policy] = scores
        print(
            policy, {k: [v["cited"], v["joint"]] for k, v in scores["policies"].items()}
        )
    if not report_data:
        raise ValueError("a visual policy is required")
    return report_data, by_question


def main(folder, predictions, output, weights=None):
    per_question = output.with_suffix(".scores.jsonl")
    comparisons = output.with_suffix(".comparisons.json")
    if output.suffix != ".json" or any(
        p.exists() for p in (output, per_question, comparisons)
    ):
        raise FileExistsError("choose a new output ending in .json")
    report_data, by_question = collect(
        Bank(folder),
        lines(predictions),
        references(folder),
        point.restore(weights) if weights else None,
    )
    paired_policies = compare(by_question, list(report_data))
    output.parent.mkdir(exist_ok=True, parents=True)
    with per_question.open("x", encoding="utf8") as file:
        for item in by_question:
            print(json.dumps(item), file=file)
    with comparisons.open("x", encoding="utf8") as file:
        json.dump(paired_policies, file, indent=2, allow_nan=False)
    with output.open("x", encoding="utf8") as file:
        json.dump(report_data, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path)
    main(**vars(parser.parse_args()))
