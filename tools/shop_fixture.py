"""Optional local integration fixture for a sibling ShopPilot checkout.

Bundle its confirmation component in memory. All props and surrounding screens are
synthetic. No service is contacted and no source or build output is written there.
"""

import argparse
import json
import os
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from tools.screen_fixture import encode

APP = r"""
import React from 'react';
import {createRoot} from 'react-dom/client';
import {flushSync} from 'react-dom';
import ConfirmationCards from './src/components/ConfirmationCards';
const root=createRoot(document.querySelector('#app'));
function view(opts){
  const {product,sku,status,index,title,subtitle,action}=opts;
  const cancelled=status==='cancelled';
  const ready=['created','cancelled','rejected'].includes(status);
  const confirm={
    confirmation_id:'C'+sku,action:action,
    status:ready?(status==='rejected'?'rejected':'approved'):'pending',
    expired:status==='expired',expires_at:'2099-12-18T15:30:00Z',
    payload:{shipping_address:{recipient_name:'测试用户',city:'示例地址'},currency:'CNY',
      total_amount_minor:12900,order_id:action==='cancel'?'T-'+sku:undefined,
      reason:'暂不需要',items:[{product_id:'p1',sku_id:sku,title:product,quantity:1,unit_price_minor:12900,currency:'CNY'}]},
    result:ready&&status!=='rejected'?{order_id:'T-'+sku,status:cancelled?'CANCELLED':'CREATED'}:undefined
  };
  const noop=()=>{};
  const record=()=>{window.clicked=true};
  flushSync(()=>root.render(status?
     <ConfirmationCards key={status+sku} confirmations={[confirm]} busy={status==='busy'}
       error={null} onResolve={record} onCancelOrder={noop} onRefresh={noop}/>:
     <section className="other">
        <small>ShopPilot / 工作空间</small>
        <h1>{title}</h1><p>{subtitle}</p>
        <div className="shelf">{['浏览商品','列表管理','最近查看'].map((x,i)=>
          <div key={i} className={index%3===i?'on':''}><b>{x}</b><p>{[product,'家庭收纳','通勤装备'][i]}</p></div>)}
        </div>
        <footer>本地演示数据 · 不提交实际订单</footer>
     </section>));
}
window.view=view;
"""
BUNDLE = r"""
const esbuild=require('esbuild'),fs=require('node:fs');
const source=fs.readFileSync(0,'utf8');
const result=esbuild.buildSync({
  bundle:true,write:false,format:'iife',jsx:'automatic',minify:true,
  stdin:{contents:source,resolveDir:process.cwd(),loader:'tsx'},
  define:{'process.env.NODE_ENV':'"production"','import.meta.env':'{}'},
  outfile:'mock.js',loader:{'.svg':'dataurl','.woff2':'empty'}});
process.stdout.write(JSON.stringify(Object.fromEntries(result.outputFiles.map(x=>[x.path.split('.').pop(),x.text]))));
"""
PAGE = """
<!doctype html><html lang=zh-CN><meta charset=utf-8>
<style>
:root{--ink:#24342a;--green:#214932;--serif:'Microsoft YaHei',sans-serif;--line:#ddd;--muted:#767e78}
*{box-sizing:border-box}body{margin:0;background:#f7f6f1;font-family:'Microsoft YaHei',sans-serif;color:var(--ink)}
body>header{display:flex;align-items:center;justify-content:space-between;font-size:14px;margin:0 0 20px;padding:15px 40px;color:#e5eae4;background:#23432f}
body>header b{font-size:22px}
#app{width:77%;margin:auto;max-width:830px}button{font:inherit}
.other{margin:54px auto 0}.other h1{font-size:31px}.other>p{font-size:19px}
.shelf{display:flex;gap:22px;margin:35px auto}.shelf>div{padding:24px 20px;background:#fff;border-radius:16px;min-width:0;flex:1}
.shelf>div.on{background:#d7e6d0;border:1px solid #9abb89}
footer{font-size:15px;color:#637366}
</style><header><b>ShopPilot</b><span>本地演示　·　商品与意向单</span></header><main id="app"></main></html>
"""
PAGES = [
    ("精选推荐", "从常用分类中选购"),
    ("浏览记录", "查看最近浏览过的商品"),
    ("对比清单", "核对规格和价格"),
    ("筛选结果", "按库存和配送范围筛选"),
    ("收藏夹", "编辑收藏夹里的商品"),
    ("配送地址", "选择本次使用的收货地址"),
    ("购物助手", "继续刚才的对话"),
    ("个人设置", "更改展示偏好"),
    ("商品详情", "查看相关规格与售后说明"),
    ("浏览更多", "返回商品列表"),
    ("更多推荐", "查看相似商品"),
    ("检索商品", "在商品列表中继续搜索"),
    ("最近的对话", "切换到另一个会话"),
]
TEXT = {
    "created": "意向单已创建",
    "cancelled": "意向单已取消",
    "rejected": "已放弃本次操作",
    "expired": "确认已过期",
    "missing": None,
}
PRODUCTS = [
    "收纳盒",
    "帆布包",
    "充电器",
    "隔热垫",
    "折叠伞",
    "阅读灯",
    "文件夹",
    "运动杯",
    "耳机架",
    "便签纸",
    "键盘托",
    "小边桌",
    "办公椅",
    "旅行箱",
    "餐具盒",
    "工具箱",
    "书立",
    "双肩包",
    "抱枕",
    "保温壶",
    "桌面风扇",
    "书签",
    "手提袋",
    "毛毯",
]


def render(page, settings):
    page.evaluate("(cfg)=>window.view(cfg)", settings)
    return cv2.imdecode(np.frombuffer(page.screenshot(), np.uint8), cv2.IMREAD_COLOR)


def make(frontend, dest, split):
    if not (frontend / "src/components/ConfirmationCards.tsx").is_file():
        raise FileNotFoundError("Expected the ShopPilot frontend source tree")
    result = subprocess.run(
        ["node", "-e", BUNDLE],
        input=APP.encode("utf8"),
        cwd=frontend,
        stdout=subprocess.PIPE,
        check=True,
        timeout=45,
    )
    assets = json.loads(result.stdout)
    folder = dest / split
    (folder / "videos").mkdir(parents=True, exist_ok=False)
    offset = {"pilot": 0, "dev": 0, "report": 12}[split]
    rng = random.Random({"pilot": 778, "dev": 1009, "report": 2203}[split])
    with (
        sync_playwright() as driver,
        (folder / "questions.jsonl").open("x", encoding="utf8") as f,
    ):
        browser = driver.chromium.launch(
            headless=True, executable_path=os.getenv("VIDEOSEEK_BROWSER")
        )
        page = browser.new_page(viewport={"width": 1024, "height": 800}, locale="zh-CN")
        page.route("**/*", lambda route: route.abort())
        page.set_content(PAGE)
        page.add_style_tag(content=assets.get("css", ""))
        page.add_script_tag(content=assets["js"])
        for i in range(3 if split == "pilot" else 12):
            group = f"shop-{split}-{i:02d}"
            product = (
                PRODUCTS[i + offset]
                if split != "pilot"
                else ["笔记本", "台灯", "外套"][i]
            )
            status = [
                "created",
                "rejected",
                "cancelled",
                "missing",
                "expired",
                "created",
                "cancelled",
                "missing",
                "rejected",
                "expired",
                "created",
                "missing",
            ][i]
            action = "cancel" if status == "cancelled" else "create"
            before = rng.randint(1, 7)
            after = rng.randint(2, 6)
            distractors = rng.sample(PAGES, before + after)
            if status == "missing":
                after = 0
            stages = (
                [None] * before
                + ["pending", "busy"]
                + ([status] if status != "missing" else [])
                + [None] * after
            )
            durations = [rng.choice([2, 3, 4, 5]) for _ in stages]
            settings = {
                "product": product,
                "sku": str(8100 + offset + i),
                "action": action,
            }
            images = []
            for t, s in enumerate(stages):
                title, subtitle = distractors.pop() if s is None else ("", "")
                frame = render(
                    page,
                    dict(settings, status=s, index=t, title=title, subtitle=subtitle),
                )
                if s == "pending" and status != "expired":
                    page.evaluate("()=>window.clicked=false")
                    btn = (
                        ".confirmation-secondary"
                        if status == "rejected"
                        else ".confirmation-primary"
                    )
                    page.locator(btn).click(timeout=4000)
                    assert page.evaluate("()=>window.clicked")
                if s == status:
                    assert TEXT[s] in page.locator("#app").inner_text()
                images.append(frame)
            key = encode(folder / "videos" / f"{i + 1:03d}.mp4", images, durations)
            start = sum(durations[: before + 2])
            reference = TEXT[status]
            facts = (
                [{"value": reference, "window": [start, start + durations[before + 2]]}]
                if reference
                else []
            )
            obj = {
                "id": group + "-result",
                "group": group,
                "source": key,
                "kind": "result" if facts else "missing",
                "question": "录屏中的这一次意向单操作，最终显示的处理结果是什么？只回答明确的界面原文，未看到结果则说明无法确认。",
                "facts": facts,
                "conflicts": [v for v in TEXT.values() if v and v != reference],
            }
            print(json.dumps(obj, ensure_ascii=False), file=f)
            print(group, status, len(stages), sum(durations), flush=True)
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("frontend", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("split", choices=["pilot", "dev", "report"])
    make(**vars(p.parse_args()))
