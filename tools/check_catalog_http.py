"""Full catalog evaluation against a running local server, without passing video ids."""

import json
from pathlib import Path

import numpy as np
import requests

from localization.decode import iou


def main():
    root = Path("results/evidence")
    reference = {
        x["qid"]: x
        for x in map(json.loads, (root / "catalog.jsonl").read_bytes().splitlines())
    }
    cases = []
    with requests.Session() as client:
        client.trust_env = False
        for row in map(json.loads, Path("data/val.jsonl").read_bytes().splitlines()):
            r = client.post(
                "http://127.0.0.1:8732/api/discover",
                json={"scope": "benchmark", "k": 3, "query": row["query"]},
                timeout=90,
            )
            r.raise_for_status()
            obj = r.json()
            assert obj["searched"] == 1519 and len(obj["hits"]) == 3
            hits = obj["hits"]
            rank = next((j for j, h in enumerate(hits, 1) if h["id"] == row["vid"]), 0)
            quality = (
                iou(hits[rank - 1]["span"], row["relevant_windows"]) if rank else 0.0
            )
            offline = reference[row["qid"]]
            cases.append(
                {
                    "qid": row["qid"],
                    "rank": rank,
                    "iou": quality,
                    "ms": obj["ms"],
                    "state": obj["cache"],
                    "top1": hits[0]["id"],
                    "same_video": hits[0]["id"] == offline["top1_after"],
                    "same_joint": (rank == 1 and quality >= 0.5)
                    == (offline["after"] == 1 and offline["iou"] >= 0.5),
                }
            )
            if len(cases) % 250 == 0:
                print(len(cases), flush=True)
    summary = {
        "queries": len(cases),
        "same_top1": sum(r["same_video"] for r in cases),
        "same_joint_top1": sum(r["same_joint"] for r in cases),
        "video_top1": sum(r["rank"] == 1 for r in cases),
        "joint_top1": sum(r["rank"] == 1 and r["iou"] >= 0.5 for r in cases),
        "joint_top3": sum(r["iou"] >= 0.5 for r in cases),
        "cache_misses": sum(r["state"] == "miss" for r in cases),
        "internal_p50_p95_ms": np.percentile([r["ms"] for r in cases], [50, 95])
        .round(2)
        .tolist(),
    }
    print(summary)
    (root / "catalog-http.json").write_text(json.dumps(summary, indent=2))
    (root / "catalog-http.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in cases)
    )


if __name__ == "__main__":
    main()
