"""Unknown video stress test. One retrieval over all 100 held-out clips, then answer on the selected file."""

import base64
import json
from collections import defaultdict

import numpy as np

from .cache import CACHE
from .fit import OUT
from .prepare import ROOT
from .review import review
from .runtime import corrected, rank_bank, verifier
from .signals import encode_phrases, phrases
from .vision import frame_strip, predict


def main():
    rows = [json.loads(s) for s in (OUT / "replay.jsonl").read_bytes().splitlines()]
    ids = sorted({r["video"] for r in rows})
    assert len(ids) == 100
    vectors = encode_phrases(
        [s for row in rows for s in phrases(row["q"], row["opts"])]
    )
    data = {}
    for key in ids:
        with np.load(CACHE / (key + ".npz")) as bank:
            data[key] = (bank["vec"], bank["flow"])
    matrix = np.stack([data[k][0] for k in ids])
    requests = defaultdict(list)
    results = []
    coef = verifier()
    # No source ID, label, or previous answer is passed to either ranking function.
    for r in rows:
        q, opts = r["q"], r["opts"]
        before, after = [
            rank_bank(ids, matrix, q, opts, vectors, flag) for flag in (False, True)
        ]
        row = {
            "id": r["id"],
            "group": r["group"],
            "target": r["video"],
            "gold": r["gold"],
            "before": before[0],
            "after": after[0],
            "rank_before": before.index(r["video"]) + 1,
            "rank_after": after.index(r["video"]) + 1,
        }
        results.append(row)
        # Score the actual returned videos, including retrieval misses.
        for key in sorted({before[0], after[0]}):
            requests[key].append((r, row))
    for j, key in enumerate(sorted(requests)):
        vec, flow = data[key]
        image, _ts = frame_strip(ROOT / "videos" / (key + ".mp4"))
        grid = base64.b64encode((CACHE / (key + ".jpg")).read_bytes()).decode()
        readings = {}
        for r, row in requests[key]:
            a = predict(image, r["q"], r["opts"])
            readings[r["id"]] = a
            if key == row["before"]:
                row["original"] = a["pick"]
        for r, row in requests[key]:
            if key != row["after"]:
                continue
            a = readings[r["id"]]
            b = review(grid, r["q"], r["opts"])
            c = corrected(r["q"], r["opts"], vectors, vec, flow, a, b, coef)
            row.update(base=a["pick"], review=b["pick"], selected=c["pick"])
        if j % 10 == 0:
            print(j, len(requests), flush=True)
    stats = {"videos": len(ids), "questions": len(rows)}
    for mode in ["before", "after"]:
        for k in (1, 5):
            stats[f"video_{mode}_r{k}"] = sum(r["rank_" + mode] <= k for r in results)
    for model, route in [
        ("original", "before"),
        ("base", "after"),
        ("selected", "after"),
    ]:
        stats["joint_" + model] = sum(
            r[route] == r["target"] and r[model] == r["gold"] for r in results
        )
    (OUT / "gallery.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (OUT / "gallery.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
