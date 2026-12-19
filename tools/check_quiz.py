"""Smoke test for the new public evaluation viewer and locally indexed demo."""

import json
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8732/api"


def main():
    with requests.Session() as client:
        client.trust_env = False
        result = client.get(BASE + "/qa-eval", timeout=30)
        result.raise_for_status()
        rows = result.json()["rows"]
        assert len(rows) == 417
        metrics = []
        for row in rows[::21]:
            key = BASE + "/qa-eval/" + str(row["id"])
            for source in ("target", "before", "after"):
                res = client.get(
                    key + "/video/" + source,
                    headers={"Range": "bytes=0-31"},
                    timeout=10,
                )
                assert res.status_code == 206 and len(res.content) == 32
            response = client.post(key + "/retry", timeout=180)
            response.raise_for_status()
            live = response.json()
            metrics.append(
                {
                    "id": row["id"],
                    **{k: [row[k], live[k]] for k in ("base", "dense", "selected")},
                }
            )
            print(row["id"], live["selected"], row["selected"], flush=True)
        checks = {
            "cases": metrics,
            "match": {
                k: sum(c[k][0] == c[k][1] for c in metrics)
                for k in ("base", "dense", "selected")
            },
        }
        demo = next(
            x
            for x in client.get(BASE + "/videos", timeout=5).json()
            if x["name"] == "demo.mp4"
        )
        resp = client.post(
            BASE + "/quiz",
            json={
                "video_id": demo["id"],
                "query": "What kind of place is shown?",
                "options": [
                    "A market with food stalls",
                    "A ski resort",
                    "An underwater cave",
                ],
            },
            timeout=180,
        )
        resp.raise_for_status()
        checks["local_demo"] = resp.json()
        print(checks["match"])
        Path("results/qa/http.json").write_text(
            json.dumps(checks, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    main()
