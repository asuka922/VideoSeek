"""Live one-pass QA and citation playback in an isolated copy of the public demo index."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from localization import point
from tools.check_agent import KEY
from tools.http_lab import live

QUESTION = "What is the person doing with the flat bread on the counter?"
OPTIONS = [
    "Operating a motorcycle",
    "Cutting the bread with a knife",
    "Throwing it into the ocean",
    "Painting the walls red",
    "Playing an electric guitar",
]


def check_view(http, url, answer, n, selected, cite):
    assert answer["video_id"] == KEY and answer["budget"] == n
    assert answer["sampler"] == selected and answer["attribution"] == cite
    assert answer["answer"] == OPTIONS["ABCDE".index(answer["choice"])]
    assert answer["usage"]["visual_calls"] == 1 and not answer["usage"]["text_calls"]
    frames = answer["frames"]
    assert sorted(frames) == frames and len(frames) == n
    assert frames[int(answer["frame"]) - 1] == answer["cite"]
    if "reader_cite" in answer:
        assert answer["reader_cite"] in frames
    frame = http.get(
        url + "/api/videos/" + KEY + "/frame", params={"at": answer["cite"]}, timeout=30
    )
    frame.raise_for_status()
    assert frame.content.startswith(b"\xff\xd8")
    assert abs(float(frame.headers["X-Frame-Time"]) - answer["cite"]) < 0.0001
    print(
        selected,
        n,
        answer["choice"],
        round(answer["cite"], 3),
        answer["fallback"],
        answer["ms"],
        flush=True,
    )


def from_browser(url, output):
    from playwright.sync_api import expect

    from tools.browser import chromium, close_player

    errors = []
    with chromium() as browser:
        page = browser.new_page(locale="zh-CN", viewport={"width": 1366, "height": 930})
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url + "/lab#qa-eval")
        page.wait_for_function(
            "!document.querySelector('#labStatus').textContent.includes('正在读取')"
        )
        summary = Path("benchmarks/summary.json")
        if summary.is_file():
            report = json.loads(summary.read_bytes()).get("next_gqa_project_split")
            if report:
                expect(page.locator("#publicQuiz")).to_be_visible()
                page.locator("#publicQuiz summary").click()
                rows = page.locator("#publicRows tr")
                count = sum(
                    len(report[key]["methods"])
                    for key in ("known_video", "gallery_top1")
                )
                expect(rows).to_have_count(1 + 2 * count)
                target = report["known_video"]["methods"]["point6"]["trained"]
                expect(
                    rows.filter(has_text="给定视频 · 学习")
                    .filter(has_text="学习引用")
                    .locator("td")
                    .last
                ).to_have_text(str(target["joint"]))
                page.locator("#publicQuiz summary").click()
        if not page.locator("#newQuizBox").evaluate("(el) => el.open"):
            page.locator("#newQuizBox summary").click()
        page.select_option("#quizVid", KEY)
        page.locator("#quizStem").fill(QUESTION)
        page.locator("#quizChoices").fill("\n".join(OPTIONS))
        page.select_option("#quizPolicy", "risk")
        expect(page.locator("#groundOptions")).to_be_hidden()
        page.locator("#quizSubmit").click()
        expect(page.locator("#quizOutput")).to_contain_text("2–4")
        page.select_option("#quizPolicy", "point")
        expect(page.locator("#groundOptions")).to_be_visible()
        page.select_option("#groundBudget", "6")
        page.select_option("#groundCite", "point")
        with page.expect_response(url + "/api/grounded-quiz", timeout=150000) as event:
            page.locator("#quizSubmit").click()
        assert event.value.ok, event.value.text()
        answer = event.value.json()
        expect(page.locator("#quizOutput")).to_contain_text(answer["answer"])
        player = page.locator("#quizPlayer")
        expect(player).to_be_visible()

        def ready(t):
            page.wait_for_function(
                """t=>{const v=document.querySelector('#quizPlayer');
                    return !v.seeking && v.readyState >= 2 && v.videoWidth > 0 && Math.abs(v.currentTime-t)<0.04}""",
                arg=t,
                timeout=15000,
            )

        print("requested citation", answer["cite"], answer["choice"], flush=True)
        ready(answer["cite"])
        shots = page.locator("#quizFrames button")
        expect(shots).to_have_count(6)
        page.wait_for_function(
            "Array.from(document.querySelectorAll('#quizFrames img')).every(img=>img.naturalWidth>0)"
        )
        index = next(i for i, t in enumerate(answer["frames"]) if t != answer["cite"])
        shots.nth(index).click()
        ready(answer["frames"][index])
        expect(shots.nth(index)).to_have_attribute("aria-pressed", "true")
        page.locator("#quizOutput button").click()
        ready(answer["cite"])
        expect(page.locator('#quizFrames [data-ref="true"]')).to_have_attribute(
            "aria-pressed", "true"
        )
        page.wait_for_timeout(400)
        page.locator("#newQuizBox").screenshot(path=output.with_suffix(".png"))
        page.set_viewport_size({"width": 390, "height": 840})
        assert page.evaluate("document.body.scrollWidth - innerWidth") <= 1
        page.locator("#newQuizBox").screenshot(path=output.with_suffix(".mobile.png"))
        # Force the browser decode-error event without altering the server-side source.
        player.dispatch_event("error")
        expect(page.locator("#quizFallback")).to_be_visible()
        page.wait_for_function("document.querySelector('#quizStill').naturalWidth>0")
        assert str(answer["cite"]) in page.locator("#quizStill").get_attribute("src")
        close_player(page)
    assert not errors, errors
    return answer


def run(output, browser):
    if (
        any(output.with_suffix(s).exists() for s in (".json", ".png", ".mobile.png"))
        or output.suffix != ".json"
    ):
        raise FileExistsError("choose a new .json output path")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as temp:
        home = Path(temp)
        os.environ["VIDEOSEEK_HOME"] = temp
        from videoseek.app import app

        (home / "library").mkdir()
        for ext in [".json", ".npy"]:
            shutil.copy2(
                Path("data/library") / (KEY + ext), home / "library" / (KEY + ext)
            )
        with live(app) as (http, url):
            endpoint = url + "/api/grounded-quiz"
            body = {
                "video_id": KEY,
                "query": QUESTION,
                "options": OPTIONS,
                "budget": 6,
                "policy": "point",
                "attribution": "point",
            }
            for change in ({"gold": "B"}, {"budget": 8}, {"options": ["a", "A"]}):
                assert (
                    http.post(endpoint, json={**body, **change}, timeout=15).status_code
                    == 422
                )

            def ask(**change):
                res = http.post(endpoint, json={**body, **change}, timeout=150)
                res.raise_for_status()
                return res.json()

            first = from_browser(url, output) if browser else ask()
            installed = point.WEIGHT.is_file()
            actual = "point" if installed else "clip"
            check_view(http, url, first, 6, actual, actual)
            assert first["fallback"] == (None if installed else "point_missing")
            gallery = ask(video_id="library", policy="uniform", attribution="reader")
            check_view(http, url, gallery, 6, "uniform", "reader")
            assert gallery["candidates"] == [KEY]
            with patch.object(point, "WEIGHT", home / "missing.pt"):
                fallback = ask(budget=3)
            check_view(http, url, fallback, 3, "clip", "clip")
            assert fallback["fallback"] == "point_missing"
    with output.open("x", encoding="utf8") as out:
        json.dump(
            {
                "browser": browser,
                "single": first,
                "gallery": gallery,
                "missing_weights": fallback,
            },
            out,
            indent=2,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--browser", action="store_true")
    run(**vars(p.parse_args()))
