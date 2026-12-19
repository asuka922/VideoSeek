"""Extra prompt-only baseline using four demonstrations from train."""

import json

import torch

from .evaluate import score
from .model import RESULT, generate, load_model, read
from .protocol import decisions, encode


def demonstrations():
    rows = read("train")
    examples = []
    for tag in ("overview", "unsupported", 1, 3):
        row = next(
            r
            for r in rows
            if r.get("observation", {}).get("review_k", r["target"]["name"]) == tag
        )
        examples.extend(row["messages"][1:])
    return examples


def main():
    torch.set_num_threads(4)
    examples = demonstrations()
    rows = read("test")
    items = [[m[0], *examples, *m[1:]] for row in rows for m, _ in decisions(row)]
    model, tok = load_model()
    outputs = []
    with model.disable_adapter():
        for i in range(0, len(items), 12):
            outputs.extend(generate(model, tok, items[i : i + 12]))
            print(len(outputs), flush=True)
    report, logs = score(rows, outputs)
    RESULT.mkdir(parents=True, exist_ok=True)
    (RESULT / "fewshot.jsonl").write_text(
        "".join(encode(x) + "\n" for x in logs), encoding="utf8"
    )
    (RESULT / "fewshot.json").write_text(
        json.dumps(
            {"metrics": report, "examples": examples}, ensure_ascii=False, indent=2
        ),
        encoding="utf8",
    )
    print(report)


if __name__ == "__main__":
    main()
