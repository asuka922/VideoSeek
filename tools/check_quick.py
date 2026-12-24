"""Fresh public-model smoke check over real loopback HTTP. Run from a clean checkout."""

import argparse
import json
import time
from pathlib import Path

from tools.check_agent import KEY
from tools.check_reviews_http import wait
from tools.http_lab import live
from videoseek.app import app


def main(output):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    with live(app) as (http, url):
        base = url + "/api"
        health = http.get(base + "/runtime", timeout=20).json()
        assert health["profiles"]["quick"] and not health["planner_ready"]
        assert (
            health["localizer"] == "adaptive"
            and health["moment_ranker"] == "distinct_sources"
        )
        assert not Path("results/report.json").exists()
        assert http.get(url + "/", timeout=10).ok
        search = http.post(
            base + "/moments",
            json={"query": "a person cutting bread", "scope": "local"},
            timeout=120,
        )
        search.raise_for_status()
        assert search.json()["hits"][0]["id"] == KEY
        body = {"video_id": KEY, "query": "画面里的人是怎么处理面饼的？"}
        t0 = time.perf_counter()
        ticket = http.post(base + "/reviews", json=body, timeout=20)
        ticket.raise_for_status()
        answer = wait(
            http, base, ticket.json()["task_id"], {"answered", "abstained", "failed"}
        )
        latency = round(1000 * (time.perf_counter() - t0))
        checks = []
        for fact in answer["facts"]:
            t = fact["at"]
            r = http.get(
                base + "/videos/" + KEY + "/frame", params={"at": t}, timeout=30
            )
            checks.append(r.ok and abs(float(r.headers["X-Frame-Time"]) - t) < 0.01)
        result = {
            "quick": True,
            "search": search.json(),
            "answer": answer,
            "frames_checked": checks,
            "question_ms": latency,
            "total_ms": round(1000 * (time.perf_counter() - started)),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(
            answer["status"],
            answer["answer"],
            answer["fallback"],
            latency,
            checks,
            flush=True,
        )
        assert answer["status"] == "answered" and checks and all(checks)
        assert (
            "adapter_missing" in answer["fallback"]
            and answer["effective_planner"] == "original"
        )
        assert answer["usage"]["frames"] <= 6 and all(
            v["video_id"] == KEY for v in answer["citations"]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
