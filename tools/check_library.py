"""API smoke check using three temporary clips of the public demo, never user uploads."""

import json
import subprocess
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from videoseek import app
from videoseek.jobs import Queue
from videoseek.retrieval import Engine


def main():
    query = "Find: Chef makes pizza and cuts it up."
    with tempfile.TemporaryDirectory() as folder:
        jobs = Queue(Path(folder))
        jobs.setup()
        for start in (0, 50, 100):
            path = Path(folder) / f"part-{start}.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-ss",
                    str(start),
                    "-i",
                    "data/demo.mp4",
                    "-t",
                    "50",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-threads",
                    "3",
                    str(path),
                ],
                check=True,
            )
            with path.open("rb") as f:
                item = jobs.submit(f, path.name)
            jobs.process(jobs.claim())
            assert jobs.get(item["id"])["state"] == "done"
            print("indexed", path.name, flush=True)
        app.jobs = jobs
        app.engine = Engine(jobs)
        rows = []
        with TestClient(app.app) as client:
            for key, mode in [
                ("library", "hybrid"),
                (item["id"], "hybrid"),
                (item["id"], "sft"),
            ]:
                res = client.post(
                    "/api/agent",
                    json={
                        "video_id": key,
                        "query": query,
                        "planner": mode,
                        "policy": "legacy",
                    },
                )
                res.raise_for_status()
                out = res.json()
                steps = [t["tool"] for t in out["trace"]]
                print(mode, key[:7], out["status"], out["answer"], steps, flush=True)
                rows.append(out)
                if key == "library":
                    assert (
                        next(t for t in out["trace"] if t["tool"] == "library_search")[
                            "searched"
                        ]
                        == 3
                    )
                if out["status"] == "answered":
                    evidence = [
                        x
                        for t in out["trace"]
                        if t["tool"] == "inspect_frames"
                        for x in t["evidence"]
                    ]
                    assert all(
                        r in evidence and r["video_id"] == out["video_id"]
                        for r in out["citations"]
                    )
                    assert (
                        client.get(
                            "/api/videos/" + out["video_id"],
                            headers={"Range": "bytes=0-31"},
                        ).status_code
                        == 206
                    )
        dest = Path("results/evidence/library-smoke.json")
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
        assert len([s for s in rows[1]["trace"] if s["tool"] == "planner"]) == 1
        assert len([s for s in rows[2]["trace"] if s["tool"] == "planner"]) == 2


if __name__ == "__main__":
    main()
