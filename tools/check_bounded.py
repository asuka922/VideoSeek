"""Replay original videos over HTTP and compare to both saved live policies."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from tools.http_lab import live


def main(output):
    archive = Path("results/qa/live-policy.jsonl")
    rows = [json.loads(line) for line in archive.read_bytes().splitlines()]
    previous = {
        p: {r["id"]: r for r in rows if r["policy"] == p} for p in ("always", "risk")
    }
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as home:
        os.environ["VIDEOSEEK_HOME"] = home
        from videoseek.app import app

        with (
            live(app) as (http, url),
            (output / "bounded.jsonl").open("x", encoding="utf8") as stream,
        ):
            response = http.get(url + "/api/qa-eval", timeout=30)
            response.raise_for_status()
            cases = response.json()["rows"]
            keys = {r["id"] for r in cases}
            if (
                len(keys) != len(cases)
                or len(rows) != len(cases) * 2
                or any(set(p) != keys for p in previous.values())
            ):
                raise ValueError("Need one live baseline per policy and question")
            current = {}
            for i, row in enumerate(cases, 1):
                key = row["id"]
                response = http.post(
                    f"{url}/api/qa-eval/{key}/retry",
                    params={"policy": "bounded"},
                    timeout=180,
                )
                response.raise_for_status()
                item = response.json()
                check = item["review_bound"]
                if check["skip"] != (item["vlm_calls"] == 1) or check["skip"] != (
                    item["dense"] is None
                ):
                    raise RuntimeError("Call accounting mismatch")
                current[key] = item
                print(json.dumps({"id": key, **item}), file=stream, flush=True)
                if i % 25 == 0 or i == 1:
                    print(i, sum(x["vlm_calls"] for x in current.values()), flush=True)
    report = {}
    full = previous["always"]
    for name, data in {**previous, "bounded": current}.items():
        report[name] = {
            "total": len(cases),
            "calls": sum(x["vlm_calls"] for x in data.values()),
            "correct": sum(data[x["id"]]["selected"] == x["gold"] for x in cases),
            "same_base": sum(x["base"] == full[k]["base"] for k, x in data.items()),
            "same_pick": sum(
                x["selected"] == full[k]["selected"] for k, x in data.items()
            ),
            "skipped": sum(x["dense"] is None for x in data.values()),
            "changed_without_review": sum(
                x["dense"] is None and x["base"] != x["selected"] for x in data.values()
            ),
        }
    print(report)
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
