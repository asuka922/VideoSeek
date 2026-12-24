"""Inspect known-video minimal pairs separately from gallery attribution."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tools.check_evidence import lines, paired_delta


def compare(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["q"], tuple(row["opts"])].append(row)
    multiple = [b for b in buckets.values() if len({r["video"] for r in b}) > 1]
    pairs = [
        b
        for b in multiple
        if len(b) == 2
        and b[0]["group"] == b[1]["group"]
        and b[0]["gold"] != b[1]["gold"]
    ]
    if not pairs:
        raise ValueError("No unambiguous answer-flipped pairs available")
    groups = [b[0]["group"] for b in pairs]
    hits = {
        k: [all(r[k] == r["gold"] for r in b) for b in pairs]
        for k in ("base", "selected")
    }
    return dict(
        questions=len(rows),
        inputs=len(buckets),
        ambiguous_inputs=len(multiple),
        ambiguous_questions=sum(map(len, multiple)),
        deterministic_top1_ceiling=sum(
            max(Counter(r["video"] for r in b).values()) for b in buckets.values()
        ),
        pairs=len(pairs),
        groups=len(set(groups)),
        base=sum(hits["base"]),
        selected=sum(hits["selected"]),
        **paired_delta(hits["selected"], hits["base"], groups),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    stats = compare(lines("results/qa/replay.jsonl"))
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    with args.dest.open("x") as f:
        print(json.dumps(stats, indent=2), file=f)
    print(stats)
