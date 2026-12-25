"""Build two silent synthetic recordings and launch a separate, reusable demo library.

When data/showcase/samples exists, no browser or external application is required.
Only the two checksum-verified local MP4s are imported. Never touch the normal library.
"""

import argparse
import json
import os
import tempfile
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

from filelock import FileLock, Timeout

from videoseek.assets import inventory, sha
from videoseek.jobs import Queue

FULL = "活动报名-完整.mp4"
CUT = "活动报名-仅进度.mp4"
CHANGE = "这次活动报名一开始选的哪场，后来换到了哪场？"
RESULT = "活动报名成功了吗？"


def render(folder):
    from tools.browser import chromium
    from tools.screen_fixture import capture, encode, scripts

    with chromium() as browser:
        page = browser.new_page(viewport={"width": 1024, "height": 640}, locale="zh-CN")
        page.goto(Path(__file__).with_name("screen_lab.html").resolve().as_uri())
        images = capture(page, next(scripts("pilot")))
    durations = [4, 6, 6, 4, 6, 4]
    info = {
        name: encode(folder / name, images[:end], durations[:end])
        for name, end in [(FULL, 6), (CUT, 4)]
    }
    with (folder / "samples.json").open("x", encoding="utf8") as out:
        json.dump(info, out, ensure_ascii=False, indent=2)


def sample_ids(folder):
    names = json.loads((folder / "samples.json").read_bytes())
    if set(names) != {FULL, CUT} or len(set(names.values())) != 2:
        raise ValueError("不完整的演示录屏清单，请选择一个新的演示目录。")
    for name, digest in names.items():
        if not (folder / name).is_file() or sha(folder / name) != digest:
            raise ValueError("演示录屏与清单不符，请选择一个新的演示目录。")
    return names


def prepare(root, *, home=None):
    root.mkdir(parents=True, exist_ok=True)
    samples = root / "samples"
    home = home or root / "library-home"
    home.mkdir(exist_ok=True)
    jobs = Queue(home)
    with FileLock(str(samples) + ".lock", timeout=30):
        if not samples.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                staging = Path(tmp) / "samples"
                staging.mkdir()
                render(staging)
                sample_ids(staging)
                staging.rename(samples)
        ids = sample_ids(samples)
    with FileLock(str(jobs.db) + ".lock", timeout=0):
        jobs.setup()
        if set(jobs.library()) - set(ids.values()):
            raise ValueError("演示库中已有其他视频，请选择新的 --root 以免混用。")
        for name, key in ids.items():
            with (samples / name).open("rb") as video:
                item = jobs.submit(video, name)
            if item["state"] == "failed":
                jobs.retry(key)
        while job := jobs.claim():
            jobs.process(job)
        if set(jobs.library()) != set(ids.values()):
            raise RuntimeError("演示入库未完成，请检查本地 CLIP 与视频解码。")
    return home, ids


def check(app, ids):
    from tools.check_reviews_http import wait
    from tools.http_lab import live

    def submit(http, base, key, question):
        body = {
            "video_id": key,
            "query": question,
            "mode": "screen",
            "screen_reader": "ocr",
        }
        headers = {"Idempotency-Key": uuid.uuid4().hex}
        ticket = http.post(base + "/reviews", json=body, headers=headers, timeout=20)
        ticket.raise_for_status()
        again = http.post(base + "/reviews", json=body, headers=headers, timeout=20)
        assert ticket.json()["task_id"] == again.json()["task_id"]
        return ticket.json()["task_id"]

    with live(app) as (http, url):
        base = url + "/api"
        key = submit(http, base, "library", CHANGE)
        paused = wait(
            http, base, key, {"needs_input", "failed", "abstained", "answered"}
        )
        assert paused["status"] == "needs_input" and not paused["usage"]["frames"]
        assert {s["id"] for s in paused["sources"]} == set(ids.values())
    with live(app) as (http, url):
        base = url + "/api"
        path = base + "/reviews/" + key
        saved = http.get(path, timeout=15).json()
        assert (
            saved["version"] == paused["version"] and saved["status"] == "needs_input"
        )
        data = {"video_id": ids[FULL], "version": saved["version"]}
        assert http.post(path + "/resume", json=data, timeout=15).status_code == 202
        assert http.post(path + "/resume", json=data, timeout=15).status_code == 409
        done = {"answered", "abstained", "failed"}
        answer = wait(http, base, key, done)
        assert answer["status"] == "answered", answer.get("answer")
        assert [f["text"] for f in answer["facts"]] == ["周一下午", "周三上午"]
        times = [f["at"] for f in answer["facts"]]
        assert 4 <= times[0] < 10 <= times[1] < 16
        for t in times:
            r = http.get(
                base + "/videos/" + ids[FULL] + "/frame", params={"at": t}, timeout=20
            )
            assert r.ok and abs(float(r.headers["X-Frame-Time"]) - t) < 1e-4
        full = wait(http, base, submit(http, base, ids[FULL], RESULT), done)
        missing = wait(http, base, submit(http, base, ids[CUT], RESULT), done)
        assert full["status"] == "answered" and "报名成功" in full["answer"]
        outcome = full["facts"][0]
        assert outcome["text"] == "报名成功" and 20 <= outcome["at"] < 26
        assert missing["status"] == "abstained" and not missing["citations"]
        for task in (answer, full, missing):
            usage = task["usage"]
            assert (
                usage["frames"] <= 6
                and not usage["visual_calls"]
                and not usage["text_calls"]
            )
        return {
            "answered": answer["answer"],
            "citation_pts": times,
            "outcome": full["answer"],
            "outcome_pts": outcome["at"],
            "cut": missing["status"],
            "duplicate_http": 409,
            "restored": True,
            "frames": [task["usage"]["frames"] for task in (answer, full, missing)],
            "ocr_reused": [
                task["usage"]["ocr_cache_hits"] for task in (answer, full, missing)
            ],
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/showcase"))
    p.add_argument("--port", type=int, default=8733)
    p.add_argument("--open", dest="open_page", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        type=Path,
        help="run the complete HTTP flow and save a new local result",
    )
    mode.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if args.check and args.check.exists():
        p.error("输出已存在，请提供新文件名。")
    from tools.launch import reuse, serve

    if (
        args.open_page
        and not args.check
        and not args.prepare_only
        and reuse(args.port, True)
    ):
        return
    status = inventory()
    if not status["profiles"]["search"] or not status["ocr"]:
        p.error(
            "请安装 requirements-demo.txt 或完整版依赖并运行 python -m tools.fetch --clip-only。"
        )
    with ExitStack() as stack:
        # A smoke run should never add test questions to the interactive history.
        scratch = None
        if args.check:
            args.root.mkdir(exist_ok=True, parents=True)
            scratch = Path(
                stack.enter_context(tempfile.TemporaryDirectory(dir=args.root))
            )
        start(args, p, serve, scratch)


def start(args, p, serve, scratch):
    now = time.monotonic()
    try:
        home, ids = prepare(args.root, home=scratch)
    except Timeout:
        p.error("演示库正在使用中，请先关闭对应的演示服务。")
    except (ValueError, RuntimeError, OSError) as exc:
        p.error(str(exc))
    print("演示库已就绪", home, round(time.monotonic() - now, 2), "s", flush=True)
    print(CHANGE, RESULT, sep="\n", flush=True)
    if args.prepare_only:
        return
    os.environ["VIDEOSEEK_HOME"] = str(home.resolve())
    from videoseek.app import app

    app.state.showcase = True
    if args.check:
        result = check(app, ids)
        args.check.parent.mkdir(exist_ok=True, parents=True)
        with args.check.open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(result)
        return
    serve(app, args.port, showcase=True, open_page=args.open_page)


if __name__ == "__main__":
    main()
