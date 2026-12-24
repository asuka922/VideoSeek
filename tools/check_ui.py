"""Exercise the actual desktop/mobile app in Chromium, with an isolated local video library."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from playwright.sync_api import expect

from tools.browser import chromium, close_player
from tools.http_lab import live


def samples(path):
    if not path:
        return [Path("data/demo.mp4")]
    case = json.loads((path / "questions.jsonl").read_bytes().splitlines()[0])
    wanted = case["pair"]
    by_id = {}
    for f in (path / "videos").glob("*.mp4"):
        with f.open("rb") as handle:
            by_id[hashlib.file_digest(handle, "sha256").hexdigest()] = f
    return [by_id[k] for k in wanted]


def check(app, output, folder, real):
    output.mkdir(parents=True, exist_ok=False)
    errors = []
    with live(app) as (_, url), chromium() as browser:
        page = browser.new_page(locale="zh-CN", viewport={"width": 1440, "height": 930})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        expect(page.locator("#health")).to_contain_text("本机就绪")
        page.locator("#sample").click()
        expect(page.locator("#status")).to_contain_text("存档")
        page.screenshot(path=output / "empty.png")
        page.locator("#file").set_input_files(
            {
                "name": "incomplete.mp4",
                "mimeType": "video/mp4",
                "buffer": b"empty sample",
            }
        )
        expect(page.locator("#ingest button")).to_have_text("重试入库", timeout=20000)
        page.reload()
        expect(page.locator("#ingest button")).to_have_text("重试入库", timeout=8500)
        with page.expect_response(lambda res: res.url.endswith("/retry")) as retry:
            page.locator("#ingest button").click()
        assert retry.value.status == 202
        expect(page.locator("#ingest button")).to_have_text("重试入库", timeout=20000)
        expect(page.locator("#files button")).to_have_count(0)
        for i, f in enumerate(samples(folder), 1):
            page.locator("#file").set_input_files(str(f.resolve()))
            if i == 1:
                expect(page.locator("#ingest")).to_contain_text(
                    re.compile("索引|提取视频特征"), timeout=30000
                )
                page.reload()
            expect(page.locator("#files button")).to_have_count(i, timeout=90000)
            expect(page.locator("#title")).to_have_text(f.name, timeout=10000)
        page.locator("#settings").click()
        page.select_option("#mode", "screen" if folder else "auto")
        page.locator("#settings").click()
        page.locator("#question").fill("这段视频的背景音乐是什么？")
        page.locator("#ask").click()
        expect(page.locator("#status")).to_have_text("证据不足", timeout=10000)
        expect(page.locator("#usage")).to_contain_text("0 帧")
        page.reload()
        expect(page.locator("#status")).to_have_text("证据不足", timeout=10000)
        page.locator("#fresh").click()
        page.wait_for_timeout(600)
        page.screenshot(path=output / "main.png", full_page=True)
        if real:
            if folder:
                page.locator("#scope").click()
                page.locator("#question").fill(
                    "活动报名中，参加场次从什么改成了什么？按先后说出两项。"
                )
                page.locator("#ask").click()
                expect(page.locator("#status")).to_have_text(
                    "请确认来源", timeout=90000
                )
                page.reload()
                expect(page.locator("#status")).to_have_text("请确认来源")
                page.screenshot(path=output / "choose.png", full_page=True)
                page.locator(".choice", has_text=samples(folder)[0].name).click()
            else:
                page.locator("#question").fill("画面里的人是怎么处理面饼的？")
                page.locator("#ask").click()
            expect(page.locator("#status")).to_have_text("已回答", timeout=160000)
            expect(page.locator("#citations button").first).to_be_visible()
            if folder:
                expect(page.locator("#answer")).to_contain_text("周三上午")
                expect(page.locator("#citations button")).to_have_count(2)
                page.locator("#citations button").last.click()
                expect(page.locator(".clip.selected")).to_have_count(1)
                page.wait_for_function(
                    "Math.abs(document.querySelector('#player').currentTime-13)<.1"
                )
            page.locator("#details summary").click()
            page.wait_for_timeout(600)
            page.screenshot(path=output / "answer.png", full_page=True)
        for width in (1280, 1024, 820, 390, 360):
            page.set_viewport_size({"width": width, "height": 844})
            page.wait_for_timeout(200)
            extra = page.evaluate("document.body.scrollWidth-innerWidth")
            if extra > 1:
                errors.append(f"overflow {width}: {extra}")
            if width == 390:
                page.screenshot(path=output / "mobile.png", full_page=True)
        page.set_viewport_size({"width": 1440, "height": 900})
        page.locator("#health").click()
        expect(page.locator("#runtime")).to_be_visible()
        page.locator("#close").click()
        page.goto(url + "/lab")
        expect(page.locator("#search")).to_be_visible()
        expect(page.locator("#hits button").first).to_be_visible(timeout=30000)
        for tab in ["multi", "queue", "bench", "tuning", "qaLab", "lookup"]:
            page.locator("#" + tab).click()
            page.wait_for_timeout(300)
        page.locator("#agentTab").click()
        expect(page.locator("#ask")).to_be_visible()
        close_player(page)
    print("errors", errors)
    if errors:
        raise AssertionError(errors)
    print("browser check passed", flush=True)


def showcase(app, output):
    from tools.launch import running
    from tools.showcase import CUT, FULL, RESULT

    output.mkdir(parents=True, exist_ok=False)
    errors = []
    app.state.showcase = True
    with live(app) as (http, url), chromium() as browser:
        assert running(int(url.rsplit(":", 1)[1]), showcase=True)
        req = http.post(
            url + "/api/jobs", files={"file": ("ignore.mp4", b"none")}, timeout=15
        )
        assert req.status_code == 409
        page = browser.new_page(locale="zh-CN", viewport={"width": 1440, "height": 970})
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url)
        expect(page.locator("#empty #sample")).to_contain_text("真实运行")
        expect(page.locator('nav a[href="/lab"]')).to_be_hidden()
        expect(page.locator("#import")).to_be_hidden()
        expect(page.locator("#files button")).to_have_count(2)
        page.wait_for_function(
            "Array.from(document.querySelectorAll('#files img')).every(i=>i.naturalWidth>0)"
        )
        page.screenshot(path=output / "start.png", full_page=True)
        page.set_viewport_size({"width": 360, "height": 790})
        assert page.evaluate("document.body.scrollWidth-innerWidth") <= 1
        expect(page.locator("#empty #sample")).to_be_in_viewport()
        page.set_viewport_size({"width": 1440, "height": 970})
        page.locator("#sample").click()
        expect(page.locator("#status")).to_have_text("请确认来源", timeout=75000)
        page.reload()
        expect(page.locator("#status")).to_have_text("请确认来源")
        page.screenshot(path=output / "confirm.png", full_page=True)
        page.locator(".choice", has_text=FULL).click()
        expect(page.locator("#status")).to_have_text("已回答", timeout=100000)
        expect(page.locator("#answer")).to_contain_text("周三上午")
        expect(page.locator("#usage")).to_contain_text("0 次视觉模型调用")
        expect(page.locator("#citations button")).to_have_count(2)
        expect(page.locator(".shots .cited")).to_have_count(2)
        for i, t in enumerate((7, 13)):
            page.locator("#citations button").nth(i).click()
            page.wait_for_function(
                """t=>{const p=document.getElementById('player');
                return !p.seeking && p.readyState>=2 && p.videoWidth>0 && Math.abs(p.currentTime-t)<0.04}""",
                arg=t,
            )
        page.locator("#details summary").click()
        page.wait_for_timeout(500)
        page.screenshot(path=output / "answer.png", full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.body.scrollWidth-innerWidth") <= 1
        page.screenshot(path=output / "mobile.png", full_page=True)
        page.set_viewport_size({"width": 1440, "height": 940})
        page.locator("#demoNext button", has_text="核对完整录屏").click()
        expect(page.locator("#title")).to_have_text(FULL)
        expect(page.locator("#status")).to_have_text("已回答", timeout=75000)
        expect(page.locator("#answer")).to_contain_text("报名成功")
        expect(page.locator("#citations button")).to_have_count(1)
        expect(page.locator("#asked")).to_have_text(RESULT)
        page.screenshot(path=output / "full.png", full_page=True)
        page.locator("#demoNext button", has_text="核对仅有进度").click()
        expect(page.locator("#title")).to_have_text(CUT)
        expect(page.locator("#asked")).to_have_text(RESULT)
        expect(page.locator("#status")).to_have_text("证据不足", timeout=75000)
        expect(page.locator("#citations button")).to_have_count(0)
        page.screenshot(path=output / "missing.png", full_page=True)
        close_player(page)
    assert not errors, errors
    print("showcase check passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--real", action="store_true")
    p.add_argument(
        "--showcase",
        type=Path,
        help="copy the two verified samples to a temporary, private test library",
    )
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as home:
        if args.showcase:
            from tools.showcase import prepare

            home = str(prepare(args.showcase, home=Path(home))[0])
        os.environ["VIDEOSEEK_HOME"] = home
        from videoseek.app import app

        if args.showcase:
            showcase(app, args.output)
        else:
            check(app, args.output, args.pilot, args.real)
