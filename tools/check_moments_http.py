"""Full HTTP comparison. Send only the query, the report gallery and a common shortlist size."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from localization.decode import iou
from tools.check_evidence import lines
from tools.http_lab import live
from videoseek.features import records


def run(dest, app):
    offline = {row["qid"]: row for row in lines(dest / "selector.jsonl")}
    rows = records("val")
    cases = []
    with live(app) as (http, url), (dest / "moments-http.jsonl").open("x") as f:
        for j, row in enumerate(rows):
            obj = {"qid": row["qid"]}

            def hit(item, row=row):
                return (
                    item["id"] == row["vid"]
                    and iou(item["span"], row["relevant_windows"]) >= 0.5
                )

            # Alternate which endpoint receives the first request to balance warm-up.
            for name in (
                ["discover", "moments"] if j % 2 == 0 else ["moments", "discover"]
            ):
                body = {"scope": "benchmark", "query": row["query"]}
                if name == "discover":
                    body["k"] = 3
                t0 = time.perf_counter()
                r = http.post(url + "/api/" + name, json=body, timeout=60)
                r.raise_for_status()
                wall = 1000 * (time.perf_counter() - t0)
                data = r.json()
                hits = data["hits"]
                ref = offline[row["qid"]]
                assert data["searched"] == 1519
                one = hit(hits[0])
                two = any(map(hit, hits[:2]))
                if name == "moments":
                    assert len(hits) == 6 and data["ranker"] != "distinct_sources"
                    matched = [[h["id"], *h["span"]] for h in hits[:2]] == ref[
                        "selected"
                    ][:2]
                    checks = [one == ref["hit1"], two == ref["hit2"]]
                else:
                    assert len(hits) == 3
                    matched = None
                    checks = [one == ref["v1"]["one"], two == ref["v1"]["switch"]]
                obj[name] = dict(
                    one=one,
                    two=two,
                    checked=all(checks),
                    video_top1=hits[0]["id"] == row["vid"],
                    **({"same_top2": matched} if matched is not None else {}),
                    ms=data["ms"],
                    wall_ms=round(wall, 2),
                    miss=data["cache"] == "miss",
                    **data["compute_ms"],
                )
                if "index_bytes" in data:
                    size = data["index_bytes"]
            print(json.dumps(obj), file=f)
            cases.append(obj)
            if (j + 1) % 250 == 0:
                print(j + 1, flush=True)
    result = {"n": len(cases), "index_bytes": size}
    from videoseek.catalog import benchmark

    result["single_index_bytes"] = benchmark().catalog.vectors.nbytes
    for name in ("discover", "moments"):
        items = [case[name] for case in cases]
        result[name] = {
            key: (
                sum(r[key] for r in items)
                if isinstance(first, bool)
                else np.percentile([r[key] for r in items], [50, 95]).round(3).tolist()
            )
            for key, first in items[0].items()
        }
    (dest / "moments-http.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as home:
        os.environ["VIDEOSEEK_HOME"] = home
        from videoseek.app import app

        run(args.dest, app)
