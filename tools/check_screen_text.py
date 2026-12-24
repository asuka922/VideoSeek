"""Diagnostic only: evaluate character readability at known instants, without QA or search."""

import argparse
import json
import time
from pathlib import Path

from videoseek.jobs import Queue
from videoseek.media import read_at
from videoseek.screen import recognize


def check(folder, dest):
    if folder.name not in ("pilot", "dev"):
        raise ValueError("Use a development split for text diagnostics")
    jobs = Queue(folder / "home-pts")
    groups = {}
    for line in (folder / "questions.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        item = groups.setdefault(row["group"], {"file": row["source"], "facts": {}})
        for fact in row["facts"]:
            at = sum(fact["window"]) * 0.5
            item["facts"][at] = fact["value"]
    stats = {}
    with dest.open("x", encoding="utf8") as out:
        for group, item in groups.items():
            frames = read_at(jobs.entry(item["file"])["file"], sorted(item["facts"]))
            for f in frames:
                fact = item["facts"][f.requested]
                for width in (384, 1024):
                    tic = time.perf_counter()
                    lines, pixels = recognize(f.bgr, width)
                    text = " ".join(v["text"] for v in lines)
                    ms = round(1000 * (time.perf_counter() - tic))
                    hit = fact in text
                    row = stats.setdefault(
                        width, {"n": 0, "correct": 0, "ms": 0, "pixels": 0}
                    )
                    row["n"] += 1
                    row["correct"] += int(hit)
                    row["ms"] += ms
                    row["pixels"] += pixels
                    print(
                        json.dumps(
                            {
                                "group": group,
                                "at": f.pts,
                                "width": width,
                                "hit": hit,
                                "fact": fact,
                                "text": text,
                                "ms": ms,
                            },
                            ensure_ascii=False,
                        ),
                        file=out,
                    )
            print(group, stats, flush=True)
    print(json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    check(args.folder, args.dest)
