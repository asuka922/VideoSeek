"""Audit the actual clicked evidence for cross-object mistakes, separately from answer matching."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from tools.check_evidence import lines
from tools.screen_score import comparison, score, summarize


def bound(row, response):
    """Independently recognize the numeric marker printed by the fixture on each cited frame."""
    refs = {e["id"]: e for e in response.get("evidence", [])}
    seen = []
    for fact in response.get("facts", []):
        view = refs.get(fact["ref"])
        if (
            not view
            or view["video_id"] != row["source"]
            or fact.get("at") not in view["frames"]
        ):
            seen.append(set())
            continue
        items = view["ocr"][view["frames"].index(fact["at"])]
        text = unicodedata.normalize("NFKC", " ".join(w["text"] for w in items))
        seen.append(set(re.findall(r"编号\s*[:#]?\s*(\d{5})(?!\d)", text)))
    if response["status"] != "answered":
        return "not_answered"
    if any(mark - {row["object"]} for mark in seen):
        return "other_id"
    if not seen or not all(mark == {row["object"]} for mark in seen):
        return "unbound"
    return "target"


def audit(rows, runs):
    lookup = {r["id"]: r for r in runs}
    if (
        len(rows) != len(runs)
        or len(lookup) != len(rows)
        or set(lookup) != {r["id"] for r in rows}
    ):
        raise ValueError("incomplete object challenge")
    details = []
    for q in rows:
        pred = lookup[q["id"]]
        attribution = bound(q, pred["response"])
        item = score(q, pred)
        item.update(marker=attribution, time_supported=item["supported"])
        item["supported"] = item["time_supported"] and attribution == "target"
        details.append(item)
    metrics = summarize(details)
    metrics["binding"] = {}
    for group, portion in [
        ("direct", [e for e in details if e["kind"] != "missing"]),
        ("missing", [e for e in details if e["kind"] == "missing"]),
    ]:
        counts = Counter(e["marker"] for e in portion)
        metrics["binding"][group] = {
            "n": len(portion),
            "time_supported": sum(e["time_supported"] for e in portion),
            **{k: counts[k] for k in ("other_id", "unbound", "target", "not_answered")},
        }
    return metrics, details


def run(folder, predictions, output):
    if output.exists():
        raise FileExistsError(output)
    rows = lines(folder / "questions.jsonl")
    methods = {}
    samples = {}
    for path in predictions:
        if path.stem in methods:
            raise ValueError("use unique method names")
        metrics, items = audit(rows, lines(path))
        methods[path.stem] = metrics
        samples[path.stem] = items
        print(
            path.stem,
            metrics["direct"]["supported"],
            metrics["binding"],
            metrics["cost"]["ocr_cache_hits"],
            flush=True,
        )
    paired = {
        name: {
            baseline: comparison(records, samples[baseline])
            for baseline in list(samples)[:i]
        }
        for i, (name, records) in enumerate(samples.items())
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as file:
        json.dump(
            {"methods": methods, "against": paired}, file, indent=2, allow_nan=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("predictions", type=Path, nargs="+")
    run(**vars(parser.parse_args()))
