"""Replay the fixed public demo queries against a TestClient, keeping every response."""

import argparse
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from tools.check_agent import KEY, QUESTIONS
from videoseek.app import app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--policy", default="legacy")
    p.add_argument("--planner", default="hybrid")
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out, TestClient(app) as client:
        assert any(v["id"] == KEY for v in client.get("/api/videos").json())
        for i, q in enumerate(QUESTIONS):
            data = {"query": q, "video_id": KEY, "planner": args.planner}
            data["policy"] = args.policy
            tic = time.perf_counter()
            r = client.post("/api/agent", json=data)
            t = round(1000 * (time.perf_counter() - tic))
            row = r.json()
            refs = [(v["video_id"], v["span"]) for v in row.get("citations", [])]
            valid = all(k == KEY and 0 <= a < b <= 150.1 for k, (a, b) in refs)
            obj = {
                "i": i,
                "http": r.status_code,
                "ms": t,
                "refs_valid": valid,
                "response": row,
            }
            print(json.dumps(obj, ensure_ascii=False), file=out, flush=True)
            print(i, r.status_code, t, row.get("answer", row.get("detail")), flush=True)


if __name__ == "__main__":
    main()
