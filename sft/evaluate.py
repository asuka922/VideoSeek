"""Paired replay. No retries, parsing repairs, regex gates or controller fallbacks."""

import contextlib
import json
import re
from collections import defaultdict

import torch

from .model import RESULT, generate, load_model, read
from .protocol import decisions, encode, parse, validate


def score(rows, outputs):
    counts = defaultdict(list)
    logs = []
    outputs = iter(outputs)
    for row in rows:
        steps = []
        for j, (_, gold) in enumerate(decisions(row)):
            raw = next(outputs)
            obj = parse(raw)
            ok = obj == gold
            name = (obj or {}).get("name") == gold["name"]
            counts["object"].append(obj is not None)
            counts["exact_call"].append(ok)
            counts["valid_contract"].append(
                validate(obj, row.get("observation") if j else None)
            )
            if not j:
                counts["route"].append(name)
                counts["route_" + gold["name"]].append(name)
                counts["first_call"].append(ok)
                if re.search("[\u4e00-\u9fff]", row["question"]):
                    counts["zh_route"].append(name)
                if gold["name"] == "search":
                    counts["search_with_args"].append(ok)
            else:
                counts["inspect_oracle"].append(ok)
                counts["inspect_k" + str(row["observation"]["review_k"])].append(ok)
            steps.append({"raw": raw, "gold": gold, "exact": ok})
        complete = all(s["exact"] for s in steps)
        counts["episode"].append(complete)
        if len(steps) > 1:
            counts["two_step"].append(complete)
        logs.append(
            {
                "question": row["question"],
                "qid": row.get("qid"),
                "obs": row.get("observation"),
                "steps": steps,
            }
        )
    assert next(outputs, None) is None
    return {
        k: {"hits": sum(v), "n": len(v), "pct": round(100 * sum(v) / len(v), 2)}
        for k, v in counts.items()
    }, logs


def main():
    torch.set_num_threads(4)
    rows = read("test")
    items = [msg for row in rows for msg, _ in decisions(row)]
    model, tok = load_model()
    RESULT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in ("base", "sft"):
        outputs = []
        with model.disable_adapter() if name == "base" else contextlib.nullcontext():
            for i in range(0, len(items), 16):
                outputs.extend(generate(model, tok, items[i : i + 16]))
                print(name, len(outputs), flush=True)
        report[name], logs = score(rows, outputs)
        (RESULT / f"{name}.jsonl").write_text(
            "".join(encode(x) + "\n" for x in logs), encoding="utf8"
        )
        print(report[name], flush=True)
    (RESULT / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
