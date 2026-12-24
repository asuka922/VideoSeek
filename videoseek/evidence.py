"""Shared task contract. Evidence identifiers, source versions and timestamps belong to the host."""

import hashlib
import math
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_PLANNER = "hybrid"
TERMINAL = {"answered", "abstained", "failed", "cancelled"}
ACTIVE = {"queued", "running"}
ID_PATTERN = "^[a-f0-9]{64}$"


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video_id: str = Field(pattern="^(?:[a-f0-9]{64}|library)$")
    query: str = Field(min_length=1, max_length=320)
    planner: Literal["original", "base", "sft", "hybrid"] = DEFAULT_PLANNER
    policy: Literal[
        "adaptive", "static", "ranked", "same", "switch", "uniform", "last"
    ] = "adaptive"
    mode: Literal["auto", "screen", "visual"] = "auto"
    confirmation: Literal["auto", "always", "never"] = "auto"
    budget: Literal[3, 6, 9] = 6
    screen_reader: Literal["vlm", "ocr", "auto"] = "auto"
    early_stop: bool = True
    ocr: bool = True

    @field_validator("query")
    @classmethod
    def clean(cls, v):
        text = " ".join(v.split())
        if not text or "<|" in text:
            raise ValueError("请输入有效的画面问题")
        return text


class StaleSource(ValueError):
    pass


def fingerprint(engine, key):
    try:
        obj = engine.jobs.entry(key)
        if not obj:
            raise StaleSource("来源已移除，请重新检索")
        stat = Path(obj["file"]).stat()
        revision = (
            key,
            engine.version(key),
            obj.get("index_version", "legacy"),
            stat.st_size,
            stat.st_mtime_ns,
        )
    except OSError as exc:
        raise StaleSource("候选文件或索引已不可用，请重新检索") from exc
    return hashlib.sha256(repr(revision).encode()).hexdigest()


def guard(engine, source):
    if fingerprint(engine, source["id"]) != source["revision"]:
        raise StaleSource("来源或索引版本已变化，请重新检索")
    return engine.jobs.entry(source["id"])


def select_source(choices, key):
    if not any(x["id"] == key for x in choices):
        raise ValueError("只能选择本次检索返回的来源")
    return key


def create(body):
    q = Question.model_validate(body)
    return {
        "request": q.model_dump(),
        "stage": "plan",
        "status": "queued",
        "planner": q.planner,
        "effective_planner": None,
        "fallback": [],
        "sources": [],
        "candidates": [],
        "trace": [],
        "evidence": [],
        "choice": None,
        "question": q.query,
        "video_id": q.video_id,
        "scope": "library" if q.video_id == "library" else "single",
        "model": "Qwen3-VL-2B-Instruct Q4_K_M",
        "answer": "",
        "citation": None,
        "citations": [],
        "facts": [],
        "reviewed": 0,
        "ms": 0.0,
        "usage": {
            "visual_calls": 0,
            "text_calls": 0,
            "frames": 0,
            "pixels": 0,
            "ocr_frames": 0,
            "ocr_cache_hits": 0,
            "ocr_computed_pixels": 0,
            "ocr_pixels": 0,
            "ocr_ms": 0.0,
            "model_ms": 0.0,
            "decode_ms": 0.0,
            "planner_calls": 0,
            "planner_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        },
    }


def record(state, tool, **data):
    state["trace"].append({"step": len(state["trace"]) + 1, "tool": tool, **data})


def stop(state, reason):
    state.update(
        status="abstained",
        stage="finished",
        answer="目前的画面证据不足。" + reason,
        facts=[],
        citations=[],
        citation=None,
    )
    record(state, "abstain", reason=reason)


def proof(state, facts):
    """Validate controller-owned references; factual entailment is measured independently."""
    views = {v["id"]: v for v in state["evidence"]}
    known = {v["id"]: v for v in state["sources"]}
    cited = {}
    files = set()
    if not facts or len(facts) > 3:
        raise ValueError("没有可核验的事实")
    for fact in facts:
        text = fact["text"].strip()
        if not text or re.search(r"\bE[0-9]+\b", text):
            raise ValueError("事实为空或含未绑定编号")
        view = views.get(fact.get("ref"))
        if view is None or view["video_id"] not in known:
            raise ValueError("引用了未查看的证据")
        src = known[view["video_id"]]
        if view["revision"] != src["revision"] or (
            state["choice"] and src["id"] != state["choice"]
        ):
            raise ValueError("引用不属于已确认的来源")
        a, b = view["span"]
        if not (0 <= a < b <= src["duration"] + 0.001) or len(view["frames"]) != 3:
            raise ValueError("证据时段无效")
        if not all(
            math.isfinite(t) and a - 0.001 <= t <= b + 0.001 for t in view["frames"]
        ):
            raise ValueError("实际帧不属于证据时段")
        at = fact.get("at")
        if at is not None and at not in view["frames"]:
            raise ValueError("引用的帧未查看")
        if fact.get("extractive") and (
            at is None
            or not any(
                item["text"] == text for item in view["ocr"][view["frames"].index(at)]
            )
        ):
            raise ValueError("引用帧中没有对应原文")
        cited[view["id"]] = view
        files.add(src["id"])
    if len(files) != 1:
        raise ValueError("不同来源的观察不可拼成同一次操作")
    if len(facts) > 1 and state.get("goal") in ("change", "combined"):
        if any(f.get("at") is None for f in facts) or facts[0]["at"] >= facts[1]["at"]:
            raise ValueError("前后关系缺少独立且有序的画面")
        if facts[0].get("subject") != facts[1].get("subject") or not facts[0].get(
            "subject"
        ):
            raise ValueError("无法核实前后属于同一对象")
    return list(cited.values())


def finish(state, facts):
    try:
        citations = proof(state, facts)
    except ValueError as exc:
        stop(state, str(exc))
        return
    parts = []
    for fact in facts:
        prefix = fact.get("label", "")
        parts.append(prefix + fact["text"].strip().rstrip("。"))
    state.update(
        status="answered",
        stage="finished",
        answer="。".join(parts) + "。",
        citation=citations[0],
        citations=citations,
        facts=facts,
        video_id=citations[0]["video_id"],
    )
    record(state, "finish", refs=[v["id"] for v in citations])
