"""Paired UI regression cases. These are synthetic fixtures, not a QA benchmark."""

import argparse
import json
import time
from pathlib import Path

from tools import screen_fixture
from tools.screen_score import score


def prepare(root, split):
    if split == "unseen":
        screen_fixture.SCRIPTS[split] = """设备租借 租借周期 一周 两周 租借成功
课程退选 退选课程 音乐欣赏 环境设计 退选失败
服务开通 服务套餐 基础套餐 专业套餐 开通成功
照片冲印 纸张类型 光面纸 绒面纸 冲印失败
快件寄出 寄件网点 滨江站 城南站 寄出成功
图书续借 续借时长 七天 十四天 续借失败
文件转存 目标文件夹 个人资料 学习笔记 转存成功
车票改签 出发时间 上午八点 下午两点 改签失败"""
    screen_fixture.make(root, split)
    folder = root / split
    rows = [
        json.loads(s) for s in (folder / "questions.jsonl").read_bytes().splitlines()
    ]
    with (folder / "phrasing.jsonl").open("x", encoding="utf8") as out:
        for cfg, offset in zip(
            screen_fixture.scripts(split), range(0, len(rows), 6), strict=True
        ):
            if split == "pilot" and offset:
                continue
            title, field = cfg["title"], cfg["field"]
            if split == "pilot":
                prompts = [
                    f"{title}成功了吗？",
                    f"{title}最后的结果是什么？",
                    f"这次{title}一开始选的哪场，后来换到了哪场？",
                    f"帮我看下{title}时间原来选的是什么，后来改成了什么？",
                ]
            else:
                prompts = [
                    f"能确认一下{title}成功了没有？",
                    f"录屏里{title}的处理结果呢？",
                    f"{title}的{field}起初选了什么，之后又换成什么了？",
                    f"{title}时先选了哪一项，后来改成哪一项？",
                ]
            for i, q in enumerate(prompts):
                for j in [1, 5] if i < 2 else [2]:
                    row = rows[offset + j]
                    print(
                        json.dumps(
                            {**row, "question": q, "id": row["id"] + str(i)},
                            ensure_ascii=False,
                        ),
                        file=out,
                    )


def check(folder, output):
    from tools.screen_eval import Engine, index, run_case

    engine = Engine(index(folder))
    counts = {}
    with output.open("x", encoding="utf8") as out:
        for line in (folder / "phrasing.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            before = time.perf_counter()
            options = {"mode": "screen", "screen_reader": "ocr"}
            response = run_case(
                engine,
                row["question"],
                row["source"],
                "adaptive",
                "hybrid",
                options,
            )
            item = {
                "id": row["id"],
                "response": response,
                "ms": round((time.perf_counter() - before) * 1000),
                "options": options,
                "policy": "adaptive",
            }
            passed = (
                score(row, item)["supported"]
                if row["facts"]
                else (response["status"] == "abstained" and not response["citations"])
            )
            print(
                json.dumps({**item, "pass": passed}, ensure_ascii=False),
                file=out,
                flush=True,
            )
            stat = counts.setdefault(row["kind"], [0, 0])
            stat[0] += int(passed)
            stat[1] += 1
            print(row["id"], passed, response["answer"][:90], flush=True)
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("pilot", "unseen"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output:
        check(args.root / args.split, args.output)
    else:
        prepare(args.root, args.split)
