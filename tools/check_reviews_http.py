"""Real loopback smoke test: terminate a whole server process while a question awaits a choice."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from tools.http_lab import live

QUESTION = "活动报名中，参加场次从什么改成了什么？按先后说出两项。"


def wait(http, base, key, status):
    start = time.monotonic()
    while time.monotonic() - start < 180:
        r = http.get(base + "/reviews/" + key, timeout=15)
        r.raise_for_status()
        obj = r.json()
        if obj["status"] in status:
            return obj
        time.sleep(0.15)
    raise TimeoutError(key)


def pause(folder, dest):
    from tools.screen_eval import index
    from videoseek.app import app

    index(folder)
    with live(app) as (http, url):
        base = url + "/api"
        r = http.post(
            base + "/reviews",
            json={
                "video_id": "library",
                "query": QUESTION,
                "confirmation": "always",
                "early_stop": False,
            },
            timeout=15,
        )
        r.raise_for_status()
        obj = wait(http, base, r.json()["task_id"], {"needs_input", "failed"})
        assert obj["status"] == "needs_input" and obj["usage"]["visual_calls"] == 0
        (dest / "pause.json").write_text(
            json.dumps(obj, ensure_ascii=False), encoding="utf8"
        )


def burst(base, req, route, n=4):
    barrier = threading.Barrier(n)

    def one(i):
        with requests.Session() as client:
            client.trust_env = False
            barrier.wait(timeout=20)
            started = time.perf_counter()
            r = client.post(base + route, json=req, timeout=180)
            submit = round(1000 * (time.perf_counter() - started))
            obj = r.json()
            if r.status_code == 202:
                obj = wait(
                    client, base, obj["task_id"], {"answered", "failed", "abstained"}
                )
            return {
                "worker": i,
                "http": r.status_code,
                "status": obj.get("status"),
                "submit_ms": submit,
                "wait_ms": obj.get("wait_ms"),
                "elapsed_ms": round(1000 * (time.perf_counter() - started)),
                "frames": obj.get("usage", {}).get("frames", 0),
            }

    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(one, range(n)))


def run(folder, dest):
    dest.mkdir(parents=True, exist_ok=False)
    # Keep this recovery test deterministic. Full-library recall is tested separately.
    sample = json.loads((folder / "questions.jsonl").read_bytes().splitlines()[0])
    subset = dest / "pair"
    (subset / "videos").mkdir(parents=True)
    for video in (folder / "videos").glob("*.mp4"):
        if hashlib.sha256(video.read_bytes()).hexdigest() in sample["pair"]:
            shutil.copy2(video, subset / "videos" / video.name)
    assert len(list((subset / "videos").glob("*.mp4"))) == 2
    os.environ["VIDEOSEEK_HOME"] = str((subset / "home-pts").resolve())
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-m",
            "tools.check_reviews_http",
            str(subset),
            str(dest),
            "--pause",
        ],
        check=True,
        timeout=240,
    )
    obj = json.loads((dest / "pause.json").read_bytes())
    choice = sample["source"]
    from videoseek.app import app

    with live(app) as (http, url):
        base = url + "/api"
        path = base + "/reviews/" + obj["task_id"]
        after = http.get(path, timeout=15).json()
        assert obj["sources"] == after["sources"] and obj["version"] == after["version"]
        payload = {"video_id": choice, "version": obj["version"]}
        other = http.post(
            path + "/resume", json={**payload, "video_id": "f" * 64}, timeout=15
        )
        assert other.status_code == 409
        first = http.post(path + "/resume", json=payload, timeout=15)
        assert first.status_code == 202
        duplicate = http.post(path + "/resume", json=payload, timeout=15)
        assert duplicate.status_code == 409
        done = wait(http, base, obj["task_id"], {"answered", "failed", "abstained"})
        (dest / "after.json").write_text(
            json.dumps(done, ensure_ascii=False), encoding="utf8"
        )
        assert done["status"] == "answered" and done["video_id"] == choice
        assert len(done["facts"]) == 2 and all(
            v["video_id"] == choice for v in done["citations"]
        )
        assert sum(t["tool"] == "library_search" for t in done["trace"]) == 1
        assert sum(t["tool"] == "finish" for t in done["trace"]) == 1
        for claim in done["facts"]:
            preview = http.get(
                f"{base}/videos/{choice}/frame", params={"at": claim["at"]}, timeout=20
            )
            assert (
                preview.status_code == 200
                and abs(float(preview.headers["X-Frame-Time"]) - claim["at"]) < 0.01
            )
        video = http.get(
            base + "/videos/" + choice, headers={"Range": "bytes=0-31"}, timeout=20
        )
        assert video.status_code == 206 and len(video.content) == 32
        request = {
            "video_id": choice,
            "query": "活动报名最初选的参加场次是什么？",
            "mode": "screen",
            "budget": 3,
        }
        # Warm both handlers for an isolated scheduling comparison.
        warm = http.post(base + "/agent", json=request, timeout=90)
        assert warm.ok
        sync = burst(base, request, "/agent")
        queued = burst(base, request, "/reviews")
        report = {
            "pause_frames": obj["usage"]["frames"],
            "after_frames": done["usage"]["frames"],
            "forged": other.status_code,
            "duplicate": duplicate.status_code,
            "sync": sync,
            "queued": queued,
        }
        (dest / "summary.json").write_text(json.dumps(report, indent=2))
        print(report)
        assert sum(v["http"] == 200 for v in sync) == 1
        assert all(
            v["http"] == 202 and v["status"] == "answered" and v["frames"] == 3
            for v in queued
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, help="pilot screen fixture directory")
    p.add_argument("dest", type=Path)
    p.add_argument("--pause", action="store_true")
    args = p.parse_args()
    os.environ["VIDEOSEEK_HOME"] = str((args.folder / "home-pts").resolve())
    (pause if args.pause else run)(args.folder, args.dest)
