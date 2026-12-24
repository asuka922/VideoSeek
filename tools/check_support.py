"""Evaluate the last text-only check with fixed contrastive evidence, independent of frame search."""

import argparse
import json
import time
from pathlib import Path

from videoseek import verification
from videoseek.local_vlm import vlm

# Handwritten development probes. Each question has a supported and a near-miss record.
PAIRS = [
    (
        "桌上的杯子是什么颜色的？",
        "桌面有一个黑色的马克杯。",
        "桌面有一个杯子，旁边是黑色的书。",
    ),
    ("小朋友在踢球吗？", "孩子用右脚把足球踢向球门。", "小朋友站在一颗足球旁。"),
    (
        "有人在演奏钢琴吗？",
        "一位女士坐在钢琴前，双手正在弹奏。",
        "一位女士站在一架钢琴旁边。",
    ),
    (
        "海报上写的是哪个城市？",
        "海报标题写着“杭州一日游”。",
        "墙上贴着一张蓝色的旅游海报。",
    ),
    ("门上的编号是多少？", "门牌上写着 316。", "房门上有一块门牌。"),
    (
        "骑车的人戴了头盔吗？",
        "骑行者头上戴着一顶蓝色头盔。",
        "骑车人从一家头盔店门前经过。",
    ),
    ("谁在擦窗户？", "身穿红色外套的男孩正在擦窗玻璃。", "有个男孩站在窗前向外看。"),
    ("水壶里装着什么？", "透明壶中装有几片柠檬和清水。", "水壶旁边放着一杯茶。"),
    (
        "孩子把积木放在哪里？",
        "小孩将积木放进绿色盒子里。",
        "小孩拿着木块，桌上有盒子。",
    ),
    ("小狗跳进水池了吗？", "小狗从岸边跳入了水池。", "池塘旁有只棕色的小狗。"),
    ("两位选手在进行什么运动？", "两个人在球场上打羽毛球。", "两名选手站在领奖台上。"),
    ("这里是否有人在游泳？", "一位男士正在泳池里游自由泳。", "一位男士坐在泳池旁边。"),
    ("画面中的火车开往哪里？", "车头的目的地牌写着上海。", "火车正驶过田野。"),
    (
        "男士的上衣上是什么图案？",
        "男子的上衣印有白色星星。",
        "男子穿着深色衣服，背后是星形路牌。",
    ),
    ("女运动员最后过线了吗？", "女子冲过了终点线。", "一名女运动员站在起跑线上。"),
    (
        "下雨时谁撑着伞？",
        "雨中一位老人撑着伞过马路。",
        "一位老人冒雨提着一把收起的伞。",
    ),
    (
        "What is the man holding?",
        "The man is holding a camera.",
        "A man stands near a camera.",
    ),
    (
        "Which way is the dog running?",
        "The dog runs toward the left.",
        "A dog runs across a green lawn.",
    ),
    (
        "What animal enters the car?",
        "A cat jumps inside a car.",
        "A cat is sitting near a car.",
    ),
    (
        "What does the boy pour into the bowl?",
        "A boy pours milk into the bowl.",
        "There is a boy next to an empty bowl.",
    ),
]


def evaluate(output, archived=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    rows = []
    tokens = 0

    def call(*args):
        nonlocal tokens
        result, usage = vlm.ask(*args)
        tokens += usage["prompt_tokens"] + usage["completion_tokens"]
        return result

    for i, (query, direct, partial) in enumerate(PAIRS):
        for truth, answer in ((True, direct), (False, partial)):
            predicted = verification.sufficient(call, query, [answer])
            rows.append({"index": i, "expected": truth, "accepted": predicted})
    archive = []
    if archived:
        for line in archived.read_bytes().splitlines():
            item = json.loads(line)
            r = item["response"]
            if r.get("facts") and not r.get("overview"):
                captions = [v["text"] for v in r["facts"]]
                accepted = verification.sufficient(call, r["question"], captions)
                archive.append({"index": item["i"], "accepted": accepted})
    report = {
        "pairs": len(PAIRS),
        "accepted_positive": sum(v["accepted"] and v["expected"] for v in rows),
        "accepted_negative": sum(v["accepted"] and not v["expected"] for v in rows),
        "tokens": tokens,
        "ms": round(1000 * (time.perf_counter() - started)),
        "replay": archive,
    }
    print(report, flush=True)
    output.write_text(json.dumps({**report, "rows": rows}, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--archived", type=Path)
    evaluate(**vars(p.parse_args()))
