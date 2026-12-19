"""Create replay trajectories from the same temporal localizer and policy as production."""

import hashlib
import json
import random
from pathlib import Path

import torch

from localization.decode import decode
from localization.evaluate import infer
from localization.review_policy import budget
from localization.train import load

from .protocol import action, decisions, encode, observation

OUT = Path("data/trajectories")
WRAPPERS = [
    [
        "{}",
        "Find: {}",
        "Locate the scene: {}",
        "Show me when this happens: {}",
        "Jump to: {}",
    ],
    ["Take me to: {}", "Find this moment: {}"],
    [
        "Which part shows this? {}",
        "Can you locate the following event: {}",
        "Go to the shot where: {}",
    ],
]
# Short, independently written prompts. No fabricated visual observations.
ZH = [
    "男孩跳进泳池|一对夫妻在走路|小猫在蹭人|有人把盘子端到桌上|人群跑过马路|女选手举起奖杯|女孩打开礼物|消防车开走|小孩摔倒了|主持人坐下来|大家举杯|狗在草地上打滚|飞机起飞|滑板落地|大巴停靠|有人打开冰箱|骑手上马|舞者转圈|男人喝水|火车进站|女人撑伞|有人敲门|小狗接住球|大厨洗菜",
    "行人过桥|司机系安全带|车子拐弯|球队进球了",
    "骑车的人突然刹车|镜头切到观众席|孩子把帽子摘了下来|一只鸟停在树梢|哪一段有人打篮球|谁在切菜|男人手里拿的是什么|有红色的出租车吗",
]
DEV = [
    "概括一下视频的起承转合|从头到尾拍到了啥|How does it unfold overall?|Give an outline of this clip.",
    "谁在唱歌，听声音能认出吗|这里的配乐叫什么|How many views does it have?|Transcribe the speaker.",
]
TEST = [
    "这条片子主要记录了什么|能不能把前后经过串起来讲讲|给没看过的人讲一下大意|三句话说完这条视频|从开头到结尾都发生了啥|画面内容整体是什么|我只想了解个大概|按时间顺序复述全片|What is this footage about?|Walk me through the entire clip.|Give me the gist.|Describe the storyline in brief.|What goes on throughout this recording?|Recap it from beginning to end.|What's the big picture here?|Tell a friend what the whole video depicts.",
    "片头那段钢琴曲的曲名是啥|能听到车鸣笛吗|他说的是哪国话|能把旁白逐字打出来吗|这位演员今年多大|这条视频现在的点赞数是多少|拍摄者的生日是哪天|当事人现在住在哪个城市|What dialect do we hear?|Can you identify the tune playing at the end?|Quote the narrator's closing line.|Is there any cheering on the soundtrack?|When was this uploaded?|How much did production cost?|How many subscribers does the creator have?|What happened to them the day after filming?",
]


def group(intros, ends):
    return [a + b for a in intros.split("|") for b in ends.split("|")]


def extras(i):
    if i:
        summaries, other = [s.split("|") for s in (DEV if i == 1 else TEST)]
    else:
        summaries = group(
            "请|麻烦你|帮我|用一句话|简单地",
            "总结整段视频|概括一下全片|介绍整条视频的内容|说说视频的主要内容|描述整个视频里发生的事|梳理全片的故事",
        ) + group(
            "Please |Briefly |Can you |I need you to |In short, ",
            "summarize this video|give a summary of the full clip|outline the whole video|describe the entire story|tell me the main events of the video|explain the full recording",
        )
        other = group(
            "请问|告诉我|我想知道|帮我查一下|你知道",
            "背景音乐是什么歌|他们说了什么|台词是什么|这个人真实姓名是什么|视频发布于哪一天|作者有多少粉丝",
        ) + group(
            "Tell me |Do you know |Can you tell me |I'd like to know |Please check ",
            "what song is playing|what the person said|what sound can be heard|the upload date|the actor's real name|the author's follower count",
        )
    for name, questions in [
        ("overview", summaries),
        ("unsupported", other),
        ("search", ZH[i].split("|")),
    ]:
        for j, q in enumerate(questions):
            kwargs = {"query": q} if name == "search" else {}
            if name == "search":
                q = (
                    ["{}", "找一下：{}", "定位：{}"][j % 3] if i == 0 else "{}"
                ).format(q)
            yield {
                "origin": "authored",
                "question": q,
                "target": action(name, **kwargs),
            }


def main():
    torch.set_num_threads(4)
    rng = random.Random(7331)
    rows, splits, (x, mask, _) = load()
    param = json.loads(Path("results/report.json").read_text())["runs"]["joint-42"][
        "param"
    ]
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = {}
    used = set()
    for i, (split, pool, total) in enumerate(
        zip(["train", "dev", "test"], splits, [256, 32, 80])
    ):
        records = list(extras(i))
        ids = []
        sources = set()
        for idx in rng.sample(list(pool), len(pool)):
            row = rows[idx]
            src = row["vid"].rsplit("_", 2)[0]
            q = row["query"].strip()
            if (
                src in sources
                or src == "RoripwjYFp8"
                or len(q) > 125
                or q.casefold() in used
            ):
                continue
            ids.append(idx)
            used.add(q.casefold())
            sources.add(src)
            if len(ids) == total:
                break
        assert len(ids) == total
        raw = infer("joint-42", x[ids], mask[ids])
        for j, idx in enumerate(ids):
            row = rows[idx]
            q = row["query"].strip()
            spans = decode(raw[j, : int(mask[idx].sum())], "joint", param)
            for span in spans:
                span[2] = round(span[2], 3)
            obs = observation(spans, budget(spans))
            records.append(
                {
                    "origin": "QVHighlights",
                    "qid": row["qid"],
                    "vid": row["vid"],
                    "source": row["vid"].rsplit("_", 2)[0],
                    "question": rng.choice(WRAPPERS[i]).format(q),
                    "target": action("search", query=q),
                    "observation": obs,
                }
            )
        rng.shuffle(records)
        for row in records:
            row["messages"] = [
                *list(decisions(row))[-1][0],
                {"role": "assistant", "content": encode(list(decisions(row))[-1][1])},
            ]
        buf = "".join(encode(r) + "\n" for r in records).encode()
        (OUT / f"{split}.jsonl").write_bytes(buf)
        manifest[split] = {
            "episodes": len(records),
            "actions": len(records) + total,
            "two_step": total,
            "sha256": hashlib.sha256(buf).hexdigest(),
        }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest)


if __name__ == "__main__":
    main()
