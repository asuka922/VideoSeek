"""One bounded controller for inline execution and checkpointed local work."""

import re
import time
from pathlib import Path

from sft.protocol import first
from sft.runtime import plan as plan_action
from videoseek import choices, media, screen, verification
from videoseek.evidence import ACTIVE, create, guard, record, stop
from videoseek.local_vlm import vlm
from videoseek.retrieval import Busy
from videoseek.video_agent import PLAN, SLOTS, TEXT, enum, normalize

MAX_MS = 180_000
MAX_TEXT_CALLS = 7


def elapsed(tic):
    return round((time.perf_counter() - tic) * 1000, 2)


class Controller:
    def __init__(self, engine, model=vlm, *, natural=None):
        self.engine = engine
        self.model = model
        # Only offline experiments opt in. Queue, API and screen tasks use the original path.
        self.natural = natural

    def step(self, state):
        if state["status"] not in ACTIVE:
            raise ValueError("任务不在运行状态")
        if state["ms"] >= MAX_MS:
            stop(state, "已达到本次执行时间上限。")
            return
        tic = time.perf_counter()
        state["status"] = "running"
        try:
            stage = state["stage"]
            if stage == "plan":
                self.plan(state)
            elif stage == "retrieve":
                choices.prepare(self.engine, state)
            elif stage == "observe":
                self.look(state)
            elif stage == "verify":
                for src in state["sources"]:
                    if any(v["video_id"] == src["id"] for v in state["evidence"]):
                        guard(self.engine, src)
                if self.natural is not None and not state["screen"]:
                    self.natural.verify(state, self.caller(state), self.engine)
                else:
                    verification.verify(state, self.caller(state))
            else:
                raise ValueError("未知任务步骤")
        finally:
            state["ms"] = round(state["ms"] + elapsed(tic), 2)

    def caller(self, state):
        def call(system, prompt, props, pictures=()):
            usage = state["usage"]
            key = "visual_calls" if pictures else "text_calls"
            limit = state["request"]["budget"] // 3 if pictures else MAX_TEXT_CALLS
            if usage[key] >= limit:
                raise ValueError("超过本次模型调用预算")
            usage[key] += 1
            tic = time.perf_counter()
            try:
                data, cost = self.model.ask(system, prompt, props, pictures)
            finally:
                usage["model_ms"] += elapsed(tic)
            for name in ("prompt_tokens", "completion_tokens"):
                usage[name] += int(cost.get(name, 0))
            return data

        return call

    def plan(self, state):
        req = state["request"]
        text = req["query"]
        if choices.AUDIO.search(text):
            state["effective_planner"] = "capability"
            record(state, "plan", route="unsupported", source="capability")
            stop(state, "当前只核查可见画面，不能识别音频。")
            return
        if req["video_id"] != "library":
            obj = self.engine.jobs.entry(req["video_id"])
            if not obj:
                raise KeyError(req["video_id"])
            entries = [obj]
        else:
            entries = list(self.engine.jobs.library().values())
            if not entries:
                raise ValueError("请先导入视频")
        use_screen = choices.screen_mode(req, text, entries)
        state.update(
            screen=use_screen, goal=choices.goal(text) if use_screen else "open"
        )
        if use_screen:
            # UI labels are read at observation time, never from filenames or annotations.
            state.update(
                phrase="computer screen showing an application form, text and controls",
                effective_planner="screen",
                stage="retrieve",
            )
            if req["ocr"] and not screen.bundled():
                state["fallback"].append("ocr_unavailable")
            record(
                state,
                "plan",
                route="screen",
                goal=state["goal"],
                source="visible_controls",
            )
            return
        mode = req["planner"]
        call = self.caller(state)

        def note(tool, **info):
            state["usage"]["planner_calls"] += 1
            state["usage"]["planner_ms"] += info["ms"]
            record(
                state,
                tool,
                **{k: info[k] for k in ("mode", "stage", "reason", "ms", "fallback")},
            )
            if info["fallback"]:
                state["fallback"].append("planner_" + str(info["reason"]))

        action = None
        if mode != "original":
            if not Path("models/tool-lora/adapter_config.json").is_file():
                state["fallback"].append("adapter_missing")
            elif not Path("models/planner-base/config.json").is_file():
                state["fallback"].append("planner_missing")
            else:
                action = plan_action(
                    "sft" if mode == "hybrid" else mode, first(text), note
                )
        if action and action["name"] == "unsupported":
            state["fallback"].append("recheck_unsupported")
            action = None
        if action:
            route = action["name"]
            query = action["arguments"].get("query", "")
            state["effective_planner"] = mode
        else:
            state["effective_planner"] = "original"
            out = call(
                PLAN,
                text,
                {"tool": enum(["search", "overview", "unsupported"]), "query": TEXT},
            )
            if out.get("_truncated"):
                stop(state, "问题规划未完整返回。")
                return
            route, query = out["tool"], out["query"]
        if route == "unsupported":
            record(state, "plan", route=route)
            stop(state, "这个问题不能仅凭可见画面核实。")
            return
        phrase = normalize(query)
        if route == "overview":
            phrase = "a sequence of scenes in a video"
        elif not phrase or re.search(r"[\u4e00-\u9fff]", phrase):
            for attempt, instruction in enumerate(
                (
                    (
                        "Translate the visual event into a short English CLIP search phrase. "
                        "Return only English in query. Example: 有人骑车吗 -> a person riding a bicycle."
                    ),
                    PLAN,
                ),
                1,
            ):
                out = call(instruction, query or text, {"query": TEXT})
                phrase = normalize(out.get("query", ""))
                if phrase and not re.search(r"[\u4e00-\u9fff]", phrase):
                    break
            else:
                stop(state, "未取得可用于检索的英文画面描述。")
                return
            record(state, "translate", query=phrase, attempt=attempt)
        state.update(phrase=phrase, overview=route == "overview", stage="retrieve")
        record(state, "plan", route=route, query=phrase)

    def look(self, state):
        req = state["request"]
        usage = state["usage"]
        if usage["frames"] + 3 > req["budget"]:
            if state["evidence"]:
                state["stage"] = "verify"
            else:
                stop(state, "没有可用的剩余看帧预算。")
            return
        policy = None if state["screen"] else self.natural
        plan = (policy or choices).next_look(self.engine, state)
        if not plan:
            stop(state, "未找到可查看的片段。")
            return
        src = plan["source"]
        obj = guard(self.engine, src)
        started = time.perf_counter()
        items = media.read_at(obj["file"], plan["times"])
        times = [v.pts for v in items]
        usage["decode_ms"] += elapsed(started)
        usage["frames"] += len(items)
        ocr = [[] for _ in items]
        if state["screen"] and req["ocr"] and screen.bundled():
            tic = time.perf_counter()
            for i, item in enumerate(items):
                if hasattr(self.engine, "frame_text"):
                    ocr[i], size, reused = self.engine.frame_text.read(
                        src["revision"], item
                    )
                else:
                    ocr[i], size, reused = (*screen.recognize(item.bgr), False)
                usage["ocr_cache_hits"] = usage.get("ocr_cache_hits", 0) + int(reused)
                usage["ocr_computed_pixels"] = usage.get("ocr_computed_pixels", 0) + (
                    0 if reused else size
                )
                usage["ocr_frames"] += 1
                usage["ocr_pixels"] += size
            usage["ocr_ms"] += elapsed(tic)
        previous = state["evidence"][-1] if state["evidence"] else None
        out = verification.optical(state, ocr)
        reader = "ocr" if out is not None else "vlm"
        if out is None:
            started = time.perf_counter()
            image, pixels = media.jpeg_strip(items)
            usage["pixels"] += pixels
            usage["decode_ms"] += elapsed(started)
            if state["screen"]:
                out = verification.observe(
                    self.caller(state), state["question"], times, ocr, image, previous
                )
            elif policy is not None and not previous:
                out = policy.observe(self.caller(state), state["question"], image)
            else:
                out = verification.blind(self.caller(state), state["question"], image)
        if out.get("_truncated"):
            stop(state, "本次观察未完整返回，已保留调用记录。")
            return
        guard(self.engine, src)
        a, b = plan["window"]
        view = {
            "id": f"E{len(state['evidence']) + 1}",
            "video_id": src["id"],
            "video_name": src["name"],
            "revision": src["revision"],
            "index_version": src["index_version"],
            "frames": times,
            "requested": plan["times"],
            "span": [min(a, *times), min(src["duration"], max(b, max(times) + 0.001))],
            "proposal": plan["proposal"],
            "window": plan["window"],
            "reader": reader,
            "observations": [out[k][:150] for k in verification.SLOTS],
            "need": out["need"],
            "ocr": ocr,
        }
        if policy is not None and not previous:
            view["need"] = policy.assess(state, view, self.caller(state))
        elif (
            not state["screen"]
            and usage["frames"] < req["budget"]
            and usage["text_calls"] < MAX_TEXT_CALLS - 2
        ):
            view["need"] = verification.gap(self.caller(state), state["question"], view)
            record(state, "assess_gap", need=view["need"])
        state["evidence"].append(view)
        view["suggested"] = view["need"]
        if policy is None:
            view["need"], view["anchor"] = verification.guide(state, view)
        else:
            view.setdefault("anchor", None)
        state["reviewed"] = len(state["evidence"])
        record(
            state,
            "inspect_frames",
            evidence_id=view["id"],
            reader=reader,
            action=plan["action"],
            after=plan["need"],
            need=view["need"],
            suggested=view["suggested"],
            anchor=view["anchor"],
            frames=times,
        )
        done = usage["frames"] >= req["budget"]
        if req["early_stop"] and view["need"] == "enough":
            done = True
            record(state, "early_stop", reason="本轮观察认为证据已足够，将核对引用。")
        state["stage"] = "verify" if done else "observe"


def run_sync(engine, request, model=vlm):
    if not SLOTS.acquire(blocking=False):
        raise Busy()
    try:
        state = create(request)
        worker = Controller(engine, model)
        while state["status"] in ACTIVE:
            worker.step(state)
        return state
    finally:
        SLOTS.release()
