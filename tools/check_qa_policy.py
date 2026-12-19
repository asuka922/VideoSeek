"""Live replay of both policies. Every request starts from the original video, with no supplied answers."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import requests

from tools.check_quiz import BASE

OUT = Path("results/qa")


def main():
    with requests.Session() as session:
        session.trust_env = False
        response = session.get(BASE + "/qa-eval", timeout=30)
        response.raise_for_status()
        examples = response.json()["rows"]
        gate = {
            r["id"]: r
            for r in map(json.loads, (OUT / "budget.jsonl").read_bytes().splitlines())
        }
        assert len(examples) == len(gate) == 417
        policies = ["risk", "always"]
        history = OUT / "live-policy.jsonl"
        rev = hashlib.sha256(
            b"".join(
                p.read_bytes()
                for p in [
                    OUT / "budget.jsonl",
                    OUT / "replay.jsonl",
                    Path("models/qa-risk.json"),
                    Path("models/qa-verifier.json"),
                    Path("qa/runtime.py"),
                    Path("qa/risk.py"),
                    Path("qa/vision.py"),
                    Path("qa/motion.py"),
                    Path("qa/signals.py"),
                    Path("qa/review.py"),
                    Path("videoseek/quiz_api.py"),
                ]
            )
        ).hexdigest()
        stats = (
            [json.loads(line) for line in history.read_bytes().splitlines()]
            if history.exists()
            else []
        )
        seen = {(r["id"], r["policy"]) for r in stats}
        if len(seen) != len(stats) or any(r["revision"] != rev for r in stats):
            raise ValueError(
                "Archive previous live-policy.jsonl before changing the experiment."
            )
        with history.open("a", encoding="utf8") as stream:
            for j, row in enumerate(examples):
                key = row["id"]
                for policy in policies if j % 2 else policies[::-1]:
                    if (key, policy) in seen:
                        continue
                    start = time.perf_counter()
                    response = session.post(
                        f"{BASE}/qa-eval/{key}/retry",
                        params={"policy": policy},
                        timeout=180,
                    )
                    response.raise_for_status()
                    item = response.json()
                    ms = round(1000 * (time.perf_counter() - start), 2)
                    expected = (
                        gate[key]
                        if policy == "risk"
                        else {"review": True, "pick": row["selected"]}
                    )
                    reviewed = item["dense"] is not None
                    assert item["vlm_calls"] == 1 + int(reviewed)
                    rec = {
                        "revision": rev,
                        "id": key,
                        "policy": policy,
                        "ms": ms,
                        "correct": item["selected"] == row["gold"],
                        "matches_pick": item["selected"] == expected["pick"],
                        "matches_route": reviewed == expected["review"],
                        "matches_base": item["base"] == row["base"],
                        "matches_review": not reviewed or item["dense"] == row["dense"],
                        **item,
                    }
                    stats.append(rec)
                    stream.write(json.dumps(rec) + "\n")
                    stream.flush()
                    if len(stats) % 50 == 0:
                        print(len(stats), ms, flush=True)
        summary = {}
        for policy in policies:
            rows = [r for r in stats if r["policy"] == policy]
            assert len(rows) == len(examples) and {r["id"] for r in rows} == set(gate)
            ms = [r["ms"] for r in rows]
            summary[policy] = {
                "questions": len(rows),
                "total_calls": sum(r["vlm_calls"] for r in rows),
                "p50_ms": round(float(np.median(ms)), 1),
                "p95_ms": round(float(np.percentile(ms, 95)), 1),
                **{
                    key: sum(r[key] for r in rows)
                    for key in (
                        "matches_pick",
                        "matches_route",
                        "matches_base",
                        "matches_review",
                        "correct",
                    )
                },
            }
        print(summary, flush=True)
        (OUT / "live-policy.json").write_text(
            json.dumps(summary, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    main()
