"""Render multiple operations on the same page. Distractor and target status may disagree."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from tools.browser import chromium
from tools.screen_fixture import capture, encode, scripts


def cases(page, cfg, n, split):
    # The split is assigned to the whole underlying scenario before selecting targets.
    rng = random.Random(f"vs-sequence-v1/{split}/{n}")
    codes = rng.sample(range(10000, 100000), 4)
    outcomes = ["处理完成", "操作失败", "已取消"]
    rng.shuffle(outcomes)
    images = []
    durations = []
    events = []
    for idx in range(3):
        before, after = cfg["before"], cfg["after"]
        if (idx + n) % 2:
            before, after = after, before
        outcome = outcomes[idx]
        states = capture(
            page,
            {
                **cfg,
                "before": before,
                "after": after,
                "outcome": outcome,
                "ticket": codes[idx],
            },
        )
        if idx == 0 and n % 3 != 0:
            images.append(states[0])
            durations.append(rng.randint(2, 6))
        # Some operation pages are left open longer. The time labels follow the
        # actual renders and are kept separately from the questions.
        atoms = []
        for frame, value in zip(
            states[1:5], [before, after, None, outcome], strict=True
        ):
            start = sum(durations)
            images.append(frame)
            durations.append(rng.randint(2, 6))
            atoms.append({"value": value, "window": [start, sum(durations)]})
        events.append(atoms)
        if (idx + n) % 4 == 1:
            images.append(states[5])
            durations.append(rng.randint(2, 4))
    prompts = [
        ("first", f"最初选的{cfg['field']}是什么？", [0]),
        ("change", f"的{cfg['field']}从什么改成了什么？", [0, 1]),
        (
            "combined",
            f"提交前最后选定的{cfg['field']}是什么？之后页面显示的结果是什么？",
            [1, 3],
        ),
        ("result", "最后显示的处理结果是什么？", [3]),
        ("missing", "最后显示的处理结果是什么？", []),
    ]
    questions = []
    for i, (kind, ask, indices) in enumerate(prompts):
        obj = (i + n) % 3 if indices else 3
        code = str(codes[obj])
        facts = [events[obj][j] for j in indices]
        conflicts = [
            v
            for v in [cfg["before"], cfg["after"], *outcomes]
            if v not in {item["value"] for item in facts}
        ]
        questions.append(
            {
                "kind": kind,
                "question": f"{cfg['title']}录屏中，编号 {code} {ask}",
                "facts": facts,
                "conflicts": conflicts,
                "object": code,
            }
        )
    return questions, images, durations


def make(root, split):
    folder = root / split
    videos = folder / "videos"
    videos.mkdir(parents=True, exist_ok=False)
    rows = []
    with chromium() as browser:
        page = browser.new_page(viewport={"width": 1024, "height": 640}, locale="zh-CN")
        page.goto(Path(__file__).with_name("screen_lab.html").resolve().as_uri())
        for n, cfg in enumerate(scripts(split)):
            prompts, images, durations = cases(page, cfg, n, split)
            group = f"{split}-{n:02d}"
            key = hashlib.sha256(f"sequence/{group}".encode()).hexdigest()[:12]
            source = encode(videos / (key + ".mp4"), images, durations, n % 3 == 1)
            for q in prompts:
                rows.append(
                    {
                        "id": group + "-" + q["kind"],
                        "source": source,
                        "group": group,
                        **q,
                    }
                )
            print(group, len(images), sum(durations), len(rows), flush=True)
    with (folder / "questions.jsonl").open("x", encoding="utf8") as out:
        for item in rows:
            print(json.dumps(item, ensure_ascii=False), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("pilot", "dev", "report"))
    make(**vars(parser.parse_args()))
