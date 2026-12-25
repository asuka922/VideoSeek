"""Live MCQA is kept independent of the labeled, read-only evaluation archive."""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from qa.runtime import answer_file, quiz
from videoseek.local_vlm import ModelUnavailable
from videoseek.retrieval import Busy
from videoseek.video_agent import SLOTS

OUT = Path("results/qa")
ROOT = Path("data/qa/videos")


class Question(BaseModel):
    policy: Literal["always", "risk", "bounded"] = "always"
    video_id: str = Field(pattern="^(?:[a-f0-9]{64}|library)$")
    query: str = Field(min_length=1, max_length=320)
    options: list[str] = Field(min_length=2, max_length=4)

    @field_validator("query")
    @classmethod
    def clean(cls, text):
        text = " ".join(text.split())
        if not text or "<|" in text:
            raise ValueError("请输入题目")
        return text

    @field_validator("options")
    @classmethod
    def clean_options(cls, values):
        v = [" ".join(x.split()) for x in values]
        if len({x.casefold() for x in v}) != len(v) or any(
            not x or len(x) > 220 or "<|" in x for x in v
        ):
            raise ValueError("请给出 2–4 个不同且非空的选项")
        return v


class GroundedQuestion(Question):
    model_config = {"extra": "forbid"}
    options: list[str] = Field(min_length=2, max_length=5)
    policy: Literal["uniform", "clip", "point"] = "point"
    budget: Literal[3, 6] = 6
    attribution: Literal["reader", "clip", "point"] = "point"

    @field_validator("options")
    @classmethod
    def clean_options(cls, values):
        v = [" ".join(x.split()) for x in values]
        if len({x.casefold() for x in v}) != len(v) or any(
            not x or len(x) > 220 or "<|" in x for x in v
        ):
            raise ValueError("请给出 2–5 个不同且非空的选项")
        return v


def load(name):
    return json.loads((OUT / f"{name}.json").read_bytes())


def cases(name):
    return {
        r["id"]: r
        for r in map(json.loads, (OUT / f"{name}.jsonl").read_bytes().splitlines())
    }


@lru_cache(maxsize=1)
def archive(revision):
    rows = cases("replay")
    diag = load("attribution")
    gallery = cases("gallery")
    for i, row in rows.items():
        row["gallery"] = gallery[i]
        row["attribution"] = diag[str(i)]
    return {
        "known": load("report"),
        "gallery": load("gallery"),
        "audit": load("audit"),
        "rows": list(rows.values()),
    }, rows


def results():
    try:
        revision = tuple(
            (OUT / name).stat().st_mtime_ns
            for name in (
                "report.json",
                "gallery.json",
                "audit.json",
                "attribution.json",
                "replay.jsonl",
                "gallery.jsonl",
            )
        )
        return archive(revision)
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, "未能加载本机的 TempCompass 逐题记录") from exc


def resolve(case_id, source):
    r = results()[1].get(case_id)
    if not r:
        raise HTTPException(404, "评测样本不存在")
    key = r["video"] if source == "target" else r["gallery"][source]
    if not re.fullmatch("[0-9_a-z]+", key):
        raise HTTPException(404, "无效素材")
    path = ROOT / (key + ".mp4")
    if not path.is_file():
        raise HTTPException(404, "评测视频未准备好")
    return r, path


def endpoints(get_engine):
    api = APIRouter()

    @api.post("/api/quiz")
    def live(body: Question):
        try:
            return quiz(
                get_engine(), body.video_id, body.query, body.options, body.policy
            )
        except KeyError as e:
            raise HTTPException(404, "视频不存在") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except (OSError, ModelUnavailable) as e:
            raise HTTPException(503, "推理模型或本地文件不可用，请检查运行日志") from e

    @api.post("/api/grounded-quiz")
    def grounded(body: GroundedQuestion):
        """Select one option and an actual viewed frame. No reference answers are accepted."""
        from videoseek.evidence import StaleSource

        try:
            from qa.point_runtime import run
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise HTTPException(
                503, "帧引用选择题需要安装完整版依赖，请参照 README。"
            ) from exc

        try:
            return run(
                get_engine(),
                body.video_id,
                body.query,
                body.options,
                body.policy,
                body.budget,
                body.attribution,
            )
        except KeyError as exc:
            raise HTTPException(404, "视频不存在") from exc
        except StaleSource as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (OSError, ModelUnavailable) as exc:
            raise HTTPException(
                503, "推理模型或本地文件不可用，请检查运行日志"
            ) from exc

    @api.get("/api/qa-eval")
    def evaluation():
        return results()[0]

    @api.get("/api/qa-eval/{case_id}/video/{source}")
    def stream(case_id: int, source: Literal["target", "before", "after"]):
        return FileResponse(resolve(case_id, source)[1], media_type="video/mp4")

    @api.post("/api/qa-eval/{case_id}/retry")
    def retry(case_id: int, policy: Literal["always", "risk", "bounded"] = "always"):
        row, path = resolve(case_id, "target")
        if not SLOTS.acquire(blocking=False):
            raise Busy()
        try:
            return answer_file(path, row["q"], row["opts"], policy=policy)
        except (OSError, ModelUnavailable, ValueError) as e:
            raise HTTPException(503, "无法完成推理，请检查本地视频与模型") from e
        finally:
            SLOTS.release()

    return api
