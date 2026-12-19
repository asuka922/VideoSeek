"""Measure loopback HTTP in an isolated library. Does not modify user indexes."""

import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests
import uvicorn


def bench(base):
    with requests.Session() as client:

        def post(path, **kwargs):
            res = client.post(base + path, timeout=120, **kwargs)
            res.raise_for_status()
            return res.json()

        def upload(i):
            with Path("data/demo.mp4").open("rb") as f:
                r = requests.post(
                    base + "/jobs", files={"file": (f"copy{i}.mp4", f)}, timeout=60
                )
                r.raise_for_status()
                return r.json()

        with ThreadPoolExecutor(4) as pool:
            tasks = list(pool.map(upload, range(4)))
        ids = {t["id"] for t in tasks}
        assert len(ids) == 1 and sum(not t["reused"] for t in tasks) == 1
        key = tasks[0]["id"]
        until = time.monotonic() + 120
        while time.monotonic() < until:
            state = client.get(base + "/jobs/" + key, timeout=10).json()
            if state["state"] in ("done", "failed"):
                break
            time.sleep(0.25)
        assert state["state"] == "done" and state["attempts"] == 1, state
        result = {
            "simultaneous_uploads": 4,
            "jobs": len(ids),
            "attempts": state["attempts"],
        }
        payload = {"query": "Chef makes pizza and cuts it up.", "scope": "local"}
        assert post("/discover", json=payload)["hits"][0]["id"] == key
        assert (
            client.get(
                base + "/videos/" + key, headers={"Range": "bytes=0-100"}, timeout=5
            ).status_code
            == 206
        )
        from videoseek.features import records

        queries = [r["query"] for r in records("val")[:50]]
        payload.update(scope="benchmark", query="a bus on a city road during rain")
        post("/discover", json=payload)
        for run in ("miss", "hit"):
            times = []
            stages = []
            for q in queries:
                payload["query"] = q
                tic = time.perf_counter()
                data = post("/discover", json=payload)
                times.append((time.perf_counter() - tic) * 1000)
                assert data["cache"] == run and len(data["hits"]) == 5
                stages.append(list(data["compute_ms"].values()))
            result[run] = {
                "requests": len(times),
                "http_ms_p50_p95": np.percentile(times, [50, 95]).round(2).tolist(),
            }
            if run == "miss":
                result["stages_ms_median"] = np.median(stages, axis=0).round(2).tolist()

        def same_request(_):
            r = requests.post(
                base + "/discover",
                json={
                    "query": "a person cooking a pizza in a kitchen",
                    "scope": "benchmark",
                },
                timeout=30,
            )
            r.raise_for_status()
            return r.json()["cache"]

        with ThreadPoolExecutor(8) as pool:
            states = list(pool.map(same_request, range(8)))
        assert states.count("miss") == 1
        result["concurrent_equal_queries"] = {
            key: states.count(key) for key in ("miss", "joined", "hit")
        }
        return result


def main():
    from videoseek import app
    from videoseek.jobs import Queue
    from videoseek.retrieval import Engine

    with TemporaryDirectory() as folder, socket.socket() as sock:
        app.jobs = Queue(Path(folder))
        app.engine = Engine(app.jobs)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app.app, access_log=False, log_level="warning")
        )
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            while not server.started:
                if not thread.is_alive():
                    raise RuntimeError("test server startup failed")
                time.sleep(0.1)
            data = bench(f"http://127.0.0.1:{port}/api")
            print(data)
            Path("results/service.json").write_text(json.dumps(data, indent=2))
        finally:
            server.should_exit = True
            thread.join()


if __name__ == "__main__":
    main()
