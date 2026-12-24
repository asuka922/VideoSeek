"""Exercise the actual desktop/mobile app in Chromium, with an isolated local video library."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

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
    with live(app) as (_, url), sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, executable_path=os.getenv("VIDEOSEEK_BROWSER")
        )
        page = browser.new_page(locale="zh-CN", viewport={"width": 1440, "height": 930})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        expect(page.locator("#health")).to_contain_text("本机就绪")
        page.locator("#sample").click()
        expect(page.locator("#status")).to_contain_text("存档")
        page.screenshot(path=output / "empty.png")
        for i, f in enumerate(samples(folder), 1):
            page.locator("#file").set_input_files(str(f.resolve()))
            expect(page.locator("#files button")).to_have_count(i, timeout=90000)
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
        browser.close()
    print("errors", errors)
    if errors:
        raise AssertionError(errors)
    print("browser check passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--real", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as home:
        os.environ["VIDEOSEEK_HOME"] = home
        from videoseek.app import app

        check(app, args.output, args.pilot, args.real)
