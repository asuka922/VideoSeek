"""Policy-independent candidates and bounded selection. No reference data is read here."""

import itertools
import re
import time

from videoseek import screen
from videoseek.evidence import fingerprint, guard, record, select_source

SCREEN = re.compile(
    r"录屏|页面|屏幕|界面|提交|修改前|选定|按钮|最初选|从什么改|状态栏|显示的处理|订单|弹窗|选项|screen|button|dialog|submitted|dropdown",
    re.IGNORECASE,
)
AUDIO = re.compile(
    r"背景音乐|什么歌|说了什么|说的什么|台词|配音|声音|听到|旁白|background music|what song|what did .* say|audio|soundtrack",
    re.IGNORECASE,
)
OUTCOME = re.compile(
    r"结果|最终|最后.*状态|成功|失败|有没有完成|是否完成|是否.*取消|已创建|outcome|final status|succeed|cancelled|completed",
    re.IGNORECASE,
)
CHANGE = re.compile(
    r"前后|从.{0,10}(?:改|变)|原来.+后来|(?:一开始|开始时|起初|原先|最初|先选).{0,24}(?:后来|之后|然后).{0,6}(?:改|变|换|选)|before and after|changed? from",
    re.IGNORECASE,
)
FIRST = re.compile(
    r"最初|开始时|修改前|原先|原来|一开始|最早|起初|initial|original|at first",
    re.IGNORECASE,
)
BOTH = re.compile(
    r"之后|分别|提交前|又是|然后|before.*(?:after|result)|and.*(?:status|result)",
    re.IGNORECASE,
)


def goal(question):
    if OUTCOME.search(question):
        return "combined" if BOTH.search(question) else "result"
    if CHANGE.search(question):
        return "change"
    if FIRST.search(question):
        return "first"
    return "open"


def screen_mode(obj, question, entries):
    if obj["mode"] != "auto":
        return obj["mode"] == "screen"
    if SCREEN.search(question) or (
        re.search(r"编号|单号", question)
        and (
            OUTCOME.search(question)
            or FIRST.search(question)
            or CHANGE.search(question)
        )
    ):
        return True
    return (
        bool(entries)
        and all(
            e.get("samples", 0) >= 5 and e.get("change_ratio", 1) < 0.4 for e in entries
        )
        and bool(
            OUTCOME.search(question)
            or CHANGE.search(question)
            or FIRST.search(question)
        )
    )


def prepare(engine, state):
    q = state["request"]
    key = q["video_id"]
    known = key != "library"
    selected = []
    if not known and state["screen"] and q["ocr"]:
        start = time.perf_counter()
        library = engine.jobs.library()
        selected = screen.shortlist(library, state["question"])
        record(
            state,
            "match_controls",
            searched=len(library),
            candidates=len(selected),
            ms=round((time.perf_counter() - start) * 1000, 2),
        )
    if selected:
        pool = engine.moments("local", state["phrase"], allowed_ids=selected)
        # Localizer and moment scores only break ties within each candidate file.
        hits = sorted(pool["hits"], key=lambda h: selected.index(h["id"]))
    else:
        pool = engine.moments("local", state["phrase"], key if known else None)
        hits = pool["hits"]
    sources = []
    seen = set()
    for hit in hits:
        vid = hit["id"]
        if vid in seen:
            continue
        seen.add(vid)
        src = engine.jobs.entry(vid)
        if not src:
            raise ValueError("候选来源已移除")
        sources.append(
            {
                "id": vid,
                "name": src["name"],
                "revision": fingerprint(engine, vid),
                "index_version": src.get("index_version", "legacy"),
                "duration": src["duration"],
                "span": hit["span"],
                "retrieval": hit["retrieval"],
            }
        )
    if not sources:
        raise ValueError("没有可用的候选来源")
    state.update(
        sources=sources,
        candidates=hits,
        ranker=pool["ranker"],
        localizer=pool["localizer"],
    )
    record(
        state,
        "library_search" if not known else "search",
        query=state["phrase"],
        searched=pool["searched"],
        ms=pool["ms"],
        cache=pool["cache"],
        ranker=pool["ranker"],
        localizer=pool["localizer"],
        candidates=len(hits),
    )
    close = len(sources) > 1 and (
        state["screen"]
        or state.get("overview")
        or abs(sources[0]["retrieval"] - sources[1]["retrieval"]) < 0.012
    )
    if not known and (
        q["confirmation"] == "always" or (q["confirmation"] == "auto" and close)
    ):
        state.update(status="needs_input", stage="choose")
        if state["screen"] and not selected and pool["searched"] > len(sources):
            reason = "当前问题未匹配到能区分录屏的文字。这里只列出部分候选。若没有目标视频，请补充页面标题、字段名称或从视频库指定文件。"
        elif len(sources) == 1:
            reason = "请确认是否继续核对这个视频。"
        else:
            reason = "多个来源可能指向不同操作，请先确认视频。"
        state["clarification"] = reason
        record(state, "clarify", reason=reason)
    else:
        if known or len(sources) == 1:
            state["choice"] = sources[0]["id"]
        state["stage"] = "observe"


def confirm(state, source):
    if state["status"] != "needs_input":
        raise ValueError("当前没有等待确认的来源")
    state.update(
        choice=select_source(state["sources"], source), stage="observe", status="queued"
    )
    record(state, "confirm", video_id=source)


def triplet(lo, hi, ratios=(0.16, 0.5, 0.84)):
    return [float(lo + (hi - lo) * r) for r in ratios]


def centers(entry):
    end = entry["duration"]
    cuts = sorted(
        set([0.0, end] + [t for t in entry.get("changes", []) if 0 < t < end])
    )
    return [(a + b) / 2 for a, b in itertools.pairwise(cuts)]


def spread(points, count):
    if len(points) <= count:
        return list(points)
    return [points[int((i + 0.5) * len(points) / count)] for i in range(count)]


def time_plan(entry, policy, look, budget, prev, need):
    """A common first survey followed by either broad or observation-conditioned coverage."""
    end = entry["duration"]
    rounds = budget // 3
    if policy == "uniform":
        return [end * (i * rounds + look + 0.5) / budget for i in range(3)], "uniform"
    if policy == "last":
        a = max(0, end - 3 * (look + 1))
        b = max(a + 0.01, end - 3 * look)
        return triplet(a, min(b, end)), "tail"
    shots = centers(entry)
    if len(shots) < 3 or entry.get("change_ratio", 1) > 0.6:
        shots = triplet(0, end, [(i + 0.5) / 12 for i in range(12)])
    taken = [t for v in prev for t in v["requested"]]
    unseen = [t for t in shots if not any(abs(t - u) < 0.04 for u in taken)]
    action = "survey" if not taken else "complement"
    if len(unseen) < 3:
        grid = [end * (i + 0.5) / 24 for i in range(24)]
        while len(unseen) < 3:
            unseen.append(
                max(
                    grid,
                    key=lambda t: min(
                        (abs(t - u) for u in unseen + taken), default=end
                    ),
                )
            )
        unseen.sort()
    if policy == "adaptive" and taken and len(unseen) > 3:
        anchor = prev[-1].get("anchor")
        if anchor is not None and need == "nearby":
            return sorted(sorted(unseen, key=lambda t: abs(t - anchor))[:3]), "nearby"
        if anchor is not None and need in ("earlier", "later"):
            # Probe the closest unexplored states on the requested side of the observation.
            priority = sorted(
                unseen,
                key=lambda t: ((t < anchor) != (need == "earlier"), abs(t - anchor)),
            )
            return sorted(priority[:3]), need
        if need == "earlier":
            return unseen[:3], "earlier"
        if need == "later":
            return unseen[-3:], "later"
    return spread(unseen, 3), action


def next_look(engine, state):
    q = state["request"]
    prev = state["evidence"]
    policy = q["policy"]
    need = prev[-1]["need"] if prev else "unknown"
    available = [
        row
        for row in state["candidates"]
        if not state["choice"] or row["id"] == state["choice"]
    ]
    if policy in ("same", "switch"):
        available.sort(
            key=lambda v: (
                (v["file_rank"], v["moment_rank"])
                if policy == "same"
                else (v["moment_rank"], v["file_rank"])
            )
        )
    used = {(v["video_id"], tuple(v.get("window", v["proposal"]))) for v in prev}
    candidates = [v for v in available if (v["id"], tuple(v["span"])) not in used]
    if not candidates:
        candidates = available
    if not candidates:
        return None
    hit = candidates[0]
    action = "ranked"
    if prev and policy == "adaptive":
        last = prev[-1]
        other = need == "another"
        options = [v for v in candidates if (v["id"] != last["video_id"]) == other]
        if options:
            hit = options[0]
            action = "switch" if other else "same"
    source = next(v for v in state["sources"] if v["id"] == hit["id"])
    entry = guard(engine, source)
    duration = entry["duration"]
    history = [v for v in prev if v["video_id"] == hit["id"]]
    a, b = hit["span"]
    temporal = state.get("overview") or state["screen"]
    if policy in ("uniform", "last") or (temporal and policy in ("adaptive", "static")):
        times, action = time_plan(
            entry, policy, len(history), q["budget"], history, need
        )
        a, b = min(times), max(times)
    else:
        if policy == "adaptive" and history:
            lo, hi = history[-1].get("window", history[-1]["proposal"])
            width = max(2.0, hi - lo)
            if need == "earlier" and lo > 0:
                a, b, action = max(0, lo - width), lo, "earlier"
            elif need == "later" and hi < duration:
                a, b, action = hi, min(duration, hi + width), "later"
        if (hit["id"], (a, b)) in used:
            times, action = time_plan(
                entry, "static", len(history), q["budget"], history, need
            )
            a, b = min(times), max(times)
        else:
            times = triplet(a, b)
    return {
        "source": source,
        "proposal": list(hit["span"]),
        "window": [a, b],
        "times": times,
        "action": action,
        "need": need,
    }
