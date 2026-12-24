"""Score archived screen tasks. An exact, auditable proxy, independent of the inference code."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from tools.check_evidence import lines, paired_delta

KINDS = ("first", "result", "change", "combined")


def normalized(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)).casefold()


def inside(t, fact):
    a, b = fact["window"]
    return a <= t < b


def ordered(words, answer):
    pos = 0
    for word in words:
        i = answer.find(word, pos)
        if i < 0:
            return False
        pos = i + len(word)
    return True


def score(row, run):
    result = run["response"]
    view = result.get("evidence")
    if view is None:
        view = [v for t in result.get("trace", []) for v in t.get("evidence", [])]
    refs = result.get("citations", [])
    facts = result.get("facts", [])
    values = row["facts"]
    expected = [normalized(f["value"]) for f in values]
    answer = normalized(result.get("answer", ""))
    status = result["status"]
    answered = status == "answered"
    correct = (
        answered
        and bool(values)
        and ordered(expected, answer)
        and not any(normalized(t) in answer for t in row["conflicts"])
    )

    def covered(items, fact):
        return any(
            r["video_id"] == row["source"] and any(inside(t, fact) for t in r["frames"])
            for r in items
        )

    coverage = bool(values) and all(covered(view, f) for f in values)
    grounded = (
        correct
        and coverage
        and bool(refs)
        and all(r["video_id"] == row["source"] and r in view for r in refs)
    )
    if grounded:
        for f in values:
            if facts:
                ok = any(
                    normalized(f["value"]) in normalized(c["text"])
                    and c.get("at") is not None
                    and inside(c["at"], f)
                    and any(
                        r["id"] == c["ref"] and c["at"] in r["frames"] for r in refs
                    )
                    for c in facts
                )
            else:
                ok = covered(refs, f)
            grounded = grounded and ok
    usage = result.get("usage", {})
    frames = usage.get("frames", sum(len(v["frames"]) for v in view))
    cost = {
        k: usage.get(k, 0)
        for k in (
            "ocr_frames",
            "ocr_cache_hits",
            "ocr_computed_pixels",
            "ocr_pixels",
            "pixels",
            "prompt_tokens",
            "completion_tokens",
            "text_calls",
            "ocr_ms",
        )
    }
    choices = {x["id"] for x in result.get("sources", [])}
    clarified = (
        status == "needs_input"
        and choices == set(row["pair"])
        and not frames
        and not refs
    )
    return {
        "id": row["id"],
        "group": row["group"],
        "kind": row["kind"],
        "answered": answered,
        "covered": coverage,
        "correct": correct,
        "supported": grounded,
        "abstained": status == "abstained",
        "error": status == "failed",
        "clarified": clarified,
        "no_look": frames == 0,
        "visual_calls": usage.get("visual_calls", result.get("reviewed", 0)),
        "frames": frames,
        "ms": run["ms"],
        **cost,
        "over_budget": frames > run["options"].get("budget", 6)
        if run["policy"] != "legacy"
        else None,
        "path": [[v["video_id"], v["frames"]] for v in view],
    }


def costs(rows):
    ms = [r["ms"] for r in rows]
    keys = (
        "visual_calls",
        "frames",
        "ocr_frames",
        "ocr_cache_hits",
        "ocr_computed_pixels",
        "pixels",
        "ocr_pixels",
        "prompt_tokens",
        "completion_tokens",
        "ms",
        "ocr_ms",
        "text_calls",
    )
    return {
        **{k: round(sum(r[k] for r in rows), 2) for k in keys},
        "p50_p95_ms": np.percentile(ms, [50, 95]).round(1).tolist() if ms else [],
    }


def group(rows):
    keys = (
        "answered",
        "correct",
        "supported",
        "covered",
        "abstained",
        "clarified",
        "no_look",
        "error",
    )
    return {"n": len(rows), **{k: int(sum(r[k] for r in rows)) for k in keys}}


def summarize(rows):
    by_kind = {
        k: group([r for r in rows if r["kind"] == k])
        for k in (*KINDS, "missing", "clarify")
    }
    valid = [r for r in rows if r["kind"] in KINDS]
    return {
        "n": len(rows),
        "groups": len({r["group"] for r in rows}),
        "direct": group(valid),
        "by_kind": by_kind,
        "cost": costs(rows),
        "direct_cost": costs(valid),
        "over_budget": sum(r["over_budget"] is True for r in rows),
    }


def checked(rows, path, partial=False):
    records = lines(path)
    ids = {r["id"]: r for r in records}
    if len(ids) != len(records) or (
        not partial and set(ids) != {r["id"] for r in rows}
    ):
        raise ValueError("Missing, duplicate or unexpected predictions")
    return [score(r, ids[r["id"]]) for r in rows if r["id"] in ids]


def comparison(a, b):
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Unpaired requests")
    valid = [(x, y) for x, y in zip(a, b, strict=True) if x["kind"] in KINDS]
    result = paired_delta(
        [x["supported"] for x, _ in valid],
        [y["supported"] for _, y in valid],
        [x["group"] for x, _ in valid],
    )
    return {
        **result,
        "n": len(valid),
        "same_first": sum(
            x["path"][:1] == y["path"][:1] and bool(x["path"]) for x, y in valid
        ),
        "second_changed": sum(
            len(x["path"]) > 1 and len(y["path"]) > 1 and x["path"][1] != y["path"][1]
            for x, y in valid
        ),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--against", type=Path, nargs="+", default=[])
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    rows = lines(args.folder / "questions.jsonl")
    selected = checked(rows, args.predictions, args.partial)
    result = summarize(selected)
    result["against"] = {
        obj.stem: comparison(selected, checked(rows, obj, args.partial))
        for obj in args.against
    }
    with args.predictions.with_suffix(".metrics.json").open(
        "x", encoding="utf8"
    ) as out:
        print(json.dumps(result, indent=2), file=out)
    with args.predictions.with_suffix(".scores.jsonl").open(
        "x", encoding="utf8"
    ) as out:
        for r in selected:
            print(json.dumps(r), file=out)
    print(
        result["direct"],
        result["by_kind"]["missing"],
        result["by_kind"]["clarify"],
        result["cost"],
    )
    if args.against:
        print(result["against"])


if __name__ == "__main__":
    main()
