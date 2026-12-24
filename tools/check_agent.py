"""Small reproducible scenario test on the public demo only. No private videos."""

import argparse
import json
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8732/api"
KEY = "e847dbe79219afc6d70225117684a7e03563e1580b6f455ece13f89747cb5a50"
QUESTIONS = [
    "画面里的人是怎么处理面饼的？",
    "厨师制作披萨的片段里，能看到哪些动作？",
    "画面中有人在滑雪吗？请找出滑雪片段。",
    "视频里的背景音乐叫什么名字？",
    "请概括视频中能看到的主要场景。",
    "披萨上的芝士是什么颜色的？",
    "找出有人在海边冲浪的画面。",
    "视频里集市的摊位上有哪些水果？",
    "在切面饼以前，案板上放的是什么？",
    "视频里街道上的人穿什么衣服？",
    "镜头里有没有地铁线路图？",
    "能看清摊位招牌上写的字吗？",
]


def check(output):
    if output.exists():
        raise FileExistsError("choose a fresh --output")
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for q in QUESTIONS:
        r = requests.post(
            BASE + "/agent", json={"query": q, "video_id": KEY}, timeout=300
        )
        value = r.json()
        print(
            r.status_code,
            q,
            value.get("answer", value.get("detail")),
            value.get("ms"),
            flush=True,
        )
        if r.ok:
            refs = value["evidence"]
            assert len(refs) * 3 <= value["request"]["budget"]
            assert all(v["video_id"] == KEY for v in refs)
            if value["status"] == "answered":
                assert value["citation"] in refs
                assert all(c in refs for c in value["citations"])
            else:
                assert value["citation"] is None
        records.append(value)
        output.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8"
        )
    assert all("trace" in row for row in records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/agent-cases.json"))
    check(**vars(parser.parse_args()))
