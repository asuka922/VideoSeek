"""Execute real local video QA. Keep reference facts out of all model calls and prompts."""

import argparse
import json
import time
from pathlib import Path

from filelock import FileLock

from videoseek.jobs import Queue
from videoseek.local_vlm import vlm
from videoseek.retrieval import Engine
from videoseek.video_agent import ask_video


class PairLibrary:
    """A fixed two-file counterfactual gallery for a clarification trial."""

    def __init__(self, jobs, ids):
        self.jobs = jobs
        self.ids = sorted(ids)
        self.lib = jobs.lib

    def entry(self, key):
        return self.jobs.entry(key) if key in self.ids else None

    def library(self):
        return {k: self.entry(k) for k in self.ids}


def index(folder, home=None):
    jobs = Queue(home or folder / "home-pts")
    jobs.root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    # Queue.setup resets interrupted jobs. Only one index builder may own it,
    # including when different comparison scripts reuse the same media bank.
    with FileLock(str(jobs.db) + ".lock", timeout=1800):
        jobs.setup()
        requested = set()
        videos = sorted((folder / "videos").glob("*.mp4"))
        for video in videos:
            with video.open("rb") as f:
                item = jobs.submit(f, video.name)
            requested.add(item["id"])
            if item["state"] == "failed":
                jobs.retry(item["id"])
            while job := jobs.claim():
                jobs.process(job)
                if not jobs.entry(job["id"]):
                    raise RuntimeError("failed to index " + job["name"])
        if (
            not requested
            or len(requested) != len(videos)
            or set(jobs.library()) != requested
        ):
            raise ValueError(
                "incomplete, duplicate or unexpected media in evaluation library"
            )
    print(
        "indexed",
        len(jobs.library()),
        round(time.perf_counter() - start, 2),
        flush=True,
    )
    return jobs


def run_case(engine, question, scope, policy, planner, options):
    """Only the user's chosen scope and question go to the agent."""
    if policy == "legacy":
        return ask_video(engine, scope, question, planner=planner)
    from videoseek.review import run_sync

    return run_sync(
        engine,
        {
            "video_id": scope,
            "query": question,
            "policy": policy,
            "planner": planner,
            **options,
        },
    )


def execute(folder, output, policy, planner, options, groups=None, only=None):
    rows = [
        json.loads(line)
        for line in (folder / "questions.jsonl").read_bytes().splitlines()
    ]
    if groups:
        rows = [r for r in rows if int(r["group"][-2:]) in groups]
    if only:
        rows = [r for r in rows if r["kind"] in only]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    jobs = index(folder)
    engine = Engine(jobs)
    with output.open("x", encoding="utf8") as out:
        for row in rows:
            question = row["question"]
            pair = row["kind"] == "clarify"
            service = Engine(PairLibrary(jobs, row["pair"])) if pair else engine
            scope = "library" if pair else row["source"]
            tic = time.perf_counter()
            try:
                val = run_case(service, question, scope, policy, planner, options)
            except Exception as exc:  # noqa: BLE001 - record failures in the denominator and continue.
                val = {"status": "failed", "detail": type(exc).__name__}
                print("error", row["id"], str(exc), flush=True)
            ms = round(1000 * (time.perf_counter() - tic))
            obj = {
                "id": row["id"],
                "ms": ms,
                "policy": policy,
                "planner": planner,
                "options": options,
                "response": val,
            }
            print(json.dumps(obj, ensure_ascii=False), file=out, flush=True)
            print(
                row["id"],
                ms,
                val["status"],
                val.get("reviewed"),
                val.get("answer", "")[:80],
                flush=True,
            )
    vlm.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--policy", default="legacy")
    p.add_argument("--planner", default="hybrid")
    p.add_argument("--options", type=json.loads, default={})
    p.add_argument("--groups", nargs="+", type=int)
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    execute(**vars(args))
