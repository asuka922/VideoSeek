"""Create local browser interaction recordings and a separate, scorer-only fact manifest.

Only synthetic input is rendered. No accounts, network, production database or user recordings.
"""

import argparse
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from playwright.sync_api import sync_playwright

# One scenario per line. No wording or expected outcome is imported by the application.
SCRIPTS = {
    "pilot": """活动报名 参加场次 周一下午 周三上午 报名成功
报告导出 文件格式 电子表格 便携文档 导出失败
材料寄送 配送方式 标准快递 门店自取 已取消""",
    "dev": """会议预订 会议室 松木厅 云杉厅 预订成功
收货设置 配送方式 普通快递 上门取件 保存失败
文档共享 访问权限 允许编辑 仅可查看 分享成功
课程申请 课程名称 设计基础 摄影入门 审核驳回
报表下载 报表类型 周报 季报 下载失败
图像处理 输出尺寸 大尺寸 中尺寸 处理完成
日程同步 同步范围 个人日历 团队日历 同步失败
工单分配 处理小组 售前小组 交付小组 分配成功
邮件发送 收件部门 市场部 技术部 发送失败
视频上传 目标目录 草稿箱 展示区 上传完成
商品上架 商品分类 办公用品 居家用品 已取消
场馆预约 预约时段 上午场 晚间场 预约成功""",
    "report": """访客登记 到访区域 北区 南区 登记完成
数据备份 存储位置 本地磁盘 共享硬盘 备份失败
素材发布 发布渠道 资讯频道 生活频道 发布成功
采购审批 采购部门 运营部 研发部 审批未通过
旅程调整 交通方式 高铁 大巴 改签成功
软件安装 安装选项 完整安装 精简安装 安装中断
会员续期 续期方案 按月续期 按年续期 续期失败
样品签收 接收仓库 东仓 西仓 签收成功
问卷投放 投放范围 全部用户 新用户 已终止
餐品预订 取餐地点 主楼食堂 东门餐厅 预订失败
项目归档 归档空间 公共空间 私人空间 归档成功
任务迁移 目标环境 测试环境 生产环境 迁移失败""",
}


def scripts(split):
    for n, line in enumerate(SCRIPTS[split].splitlines()):
        title, field, initial, change, outcome = line.split()
        yield {
            "title": title,
            "field": field,
            "before": initial,
            "after": change,
            "outcome": outcome,
            "actor": ["小徐", "小宁", "小金", "小姚"][n % 4],
            "operation": ["确认提交", "继续", "执行操作"][n % 3],
            "pending": ["正在处理", "提交中", "等待响应"][n % 3],
            "theme": split,
            "compact": n % 3 == 1,
            "accent": ["#1559a3", "#7242a2", "#166349", "#ac4c19"][n % 4],
        }


def capture(page, cfg):
    page.evaluate("(config)=>window.setup(config)", cfg)
    images = []
    for step in range(6):
        if step:
            page.locator("button").click()
            page.mouse.move(5, 5)
        assert page.locator("body").get_attribute("data-step") == str(step)
        images.append(
            cv2.imdecode(np.frombuffer(page.screenshot(), np.uint8), cv2.IMREAD_COLOR)
        )
    return images


def encode(path, images, durations, vfr=False):
    if path.exists():
        raise FileExistsError(path)
    # Hold each real browser state for a known presentation interval. VFR uses 2 and 8 Hz.
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=8)
        stream.width = images[0].shape[1]
        stream.height = images[0].shape[0]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "veryfast", "threads": "3", "bf": "0"}
        clock = 0
        for step, (image, seconds) in enumerate(zip(images, durations, strict=True)):
            until = clock + int(seconds * 8)
            spacing = (4 if step % 2 == 0 else 1) if vfr else 1
            while clock < until:
                f = av.VideoFrame.from_ndarray(image, format="bgr24")
                f.time_base = Fraction(1, 8)
                f.pts = clock
                for packet in stream.encode(f):
                    output.mux(packet)
                clock += spacing
        for packet in stream.encode():
            output.mux(packet)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def questions(cfg, group, full, cut, times):
    a, b, c, d, e = times[:5]
    title, field = cfg["title"], cfg["field"]

    def atom(key, start, end):
        return {"value": cfg[key], "window": [start, end]}

    original = atom("before", a, b)
    updated = atom("after", b, c)
    final = atom("outcome", d, e)
    first = [
        f"{title}最初选的{field}是什么？",
        f"在{title}的录屏里，修改前的{field}是哪一项？",
    ]
    last = [
        f"{title}最后明确显示的处理结果是什么？请按画面原文回答。",
        f"{title}最终有没有结果？只说页面中明确出现的最终状态，若只有进度则说明无法判断。",
    ]
    change = [
        f"{title}中，{field}从什么改成了什么？按先后说出两项。",
        f"{title}时，{field}修改前后分别显示了什么？请按原文回答。",
    ]
    combine = [
        f"{title}提交前最后选定的{field}是什么？之后页面显示的最终结果是什么？",
        f"{title}最后提交的是哪种{field}，最终状态又是什么？请按画面原文分别回答。",
    ]
    style = int(group[-2:]) % 2
    rows = [
        ("first", first[style], full, [original]),
        ("result", last[style], full, [final]),
        ("change", change[style], full, [original, updated]),
        ("combined", combine[style], full, [updated, final]),
        ("clarify", last[style], full, [final]),
        ("missing", last[style], cut, []),
    ]
    for kind, question, source, facts in rows:
        yield {
            "id": f"{group}-{kind}",
            "group": group,
            "kind": kind,
            "question": question,
            "source": source,
            "pair": [full, cut],
            "facts": facts,
            "conflicts": [
                cfg[k]
                for k in ("before", "after", "outcome")
                if cfg[k] not in [f["value"] for f in facts]
            ],
        }


def make(root, split):
    dest = root / split
    videos = dest / "videos"
    videos.mkdir(parents=True, exist_ok=False)
    items = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(
            headless=True, executable_path=os.getenv("VIDEOSEEK_BROWSER")
        )
        page = browser.new_page(viewport={"width": 1024, "height": 640}, locale="zh-CN")
        page.goto(Path(__file__).with_name("screen_lab.html").resolve().as_uri())
        for n, cfg in enumerate(scripts(split)):
            group = f"{split}-{n:02d}"
            images = capture(page, cfg)
            durations = [
                [4, 6, 6, 4, 6, 4],
                [2, 4, 8, 6, 6, 0],
                [6, 8, 4, 4, 4, 6],
                [2, 6, 4, 4, 8, 6],
            ][n % 4]
            times = np.cumsum(durations).tolist()

            # File names carry no script or result. Only the evaluator reads this manifest.
            def create(
                end, n_images=n, group_id=group, images=images, durations=durations
            ):
                key = hashlib.sha256(f"{group_id}.{end}".encode()).hexdigest()[:12]
                return encode(
                    videos / (key + ".mp4"),
                    images[:end],
                    durations[:end],
                    n_images % 3 == 2,
                )

            full, cut = create(6), create(4)
            items.extend(questions(cfg, group, full, cut, times))
            print(group, len(items), flush=True)
        browser.close()
    with (dest / "questions.jsonl").open("x", encoding="utf8") as f:
        for row in items:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print(
        len(items), "questions", len(list(videos.glob("*.mp4"))), "videos", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=SCRIPTS)
    args = p.parse_args()
    make(args.root, args.split)
