"""VideoSeek. Single-process local API with a durable video indexing queue."""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi import Path as Param
from fastapi import Query as Parameter
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from videoseek.assets import inventory
from videoseek.catalog import ROOT
from videoseek.evidence import Question
from videoseek.jobs import LIMIT, Queue
from videoseek.local_vlm import ModelUnavailable, vlm
from videoseek.media import read_at
from videoseek.quiz_api import endpoints
from videoseek.retrieval import Busy, Engine
from videoseek.review import run_sync
from videoseek.review_api import invoke, routes
from videoseek.tasks import Reviews
from videoseek.video_agent import ask_video

jobs = Queue(Path(os.getenv("VIDEOSEEK_HOME", "data")))
engine = Engine(jobs)
VideoID = Annotated[str, Param(pattern="^[a-f0-9]{64}$")]


@asynccontextmanager
async def lifespan(app):
    with jobs.running():
        app.state.reviews = Reviews(engine)
        try:
            with app.state.reviews.running():
                yield
        finally:
            vlm.close()


app = FastAPI(title="VideoSeek", version="4.0", lifespan=lifespan)
app.include_router(routes)
app.include_router(endpoints(lambda: engine))
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


@app.middleware("http")
async def check_upload(request: Request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin != "http://" + request.headers.get("host", ""):
            return JSONResponse({"detail": "仅允许同源请求"}, status_code=403)
        if request.url.path.rstrip("/") == "/api/jobs":
            length = request.headers.get("content-length", "")
            if not length.isdigit() or int(length) > LIMIT + 65536:
                return JSONResponse(
                    {"detail": "请上传不超过 256 MiB 的 MP4"}, status_code=413
                )
    return await call_next(request)


@app.exception_handler(Busy)
def busy(request, exc):
    return JSONResponse(
        {"detail": "检索繁忙，请稍后重试"},
        status_code=429,
        headers={"Retry-After": "1"},
    )


@app.get("/")
def page():
    return FileResponse("web/index.html")


@app.get("/lab")
def lab():
    return FileResponse("web/lab.html")


@app.get("/review.js")
def client_script():
    return FileResponse("web/review.js", media_type="text/javascript")


@app.get("/review.css")
def client_style():
    return FileResponse("web/review.css", media_type="text/css")


@app.get("/api/runtime")
def runtime():
    return {
        **inventory(),
        "service": "VideoSeek",
        "showcase": getattr(app.state, "showcase", False),
    }


@app.get("/api/videos/{key}/frame")
def preview(key: VideoID, at: float = Parameter(ge=0, allow_inf_nan=False)):
    import cv2

    item = jobs.entry(key)
    if not item:
        raise HTTPException(404, "视频不可用")
    if at >= item["duration"] + 0.001:
        raise HTTPException(422, "指定时间超出视频")
    try:
        point = read_at(item["file"], [at])[0]
        img = point.bgr
        h, w = img.shape[:2]
        scale = min(1.0, 640 / w, 480 / h)
        pic = cv2.resize(
            img,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        ok, buf = cv2.imencode(".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("画面预览失败")
        return Response(
            buf.tobytes(),
            media_type="image/jpeg",
            headers={
                "X-Frame-Time": str(point.pts),
                "Cache-Control": "private, max-age=60",
            },
        )
    except (OSError, ValueError, cv2.error) as exc:
        raise HTTPException(422, "所选帧不可用") from exc


@app.get("/api/videos")
def videos():
    return [
        {k: row[k] for k in ("name", "id", "duration")}
        for row in jobs.library().values()
    ]


@app.get("/api/videos/{key}")
def stream(key: VideoID):
    item = jobs.entry(key)
    if not item:
        raise HTTPException(404, "视频不可用")
    return FileResponse(item["file"])


@app.post("/api/jobs", status_code=202)
def submit(file: UploadFile):
    if getattr(app.state, "showcase", False):
        raise HTTPException(409, "当前是独立演示库。打开常规工作台即可导入自己的视频。")
    try:
        return jobs.submit(file.file, file.filename or "")
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except OverflowError as e:
        raise HTTPException(429, str(e)) from e


@app.get("/api/jobs")
def recent():
    return jobs.recent()


@app.get("/api/jobs/{key}")
def status(key: VideoID):
    item = jobs.get(key)
    if not item:
        raise HTTPException(404, "找不到任务")
    return item


@app.post("/api/jobs/{key}/retry", status_code=202)
def retry(key: VideoID):
    try:
        return jobs.retry(key)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    except OverflowError as e:
        raise HTTPException(429, str(e)) from e


@app.get("/api/metrics")
def metrics():
    return {
        "search": engine.cache.snapshot(),
        "reviews": app.state.reviews.counts(),
        "benchmark": (ROOT / "meta.json").exists(),
    }


class Text(BaseModel):
    query: str = Field(min_length=1, max_length=320)

    @field_validator("query")
    @classmethod
    def clean(cls, s):
        if not s.strip():
            raise ValueError("查询为空")
        return " ".join(s.split())


class Query(Text):
    video_id: str = Field(pattern="^[a-f0-9]{64}$")


class LibraryQuery(Text):
    scope: Literal["local", "benchmark"] = "local"
    k: int = Field(default=5, ge=1, le=10)


@app.post("/api/search")
def find(body: Query):
    try:
        return engine.one(body.video_id, body.query)
    except KeyError as e:
        raise HTTPException(404, "视频不存在") from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/discover")
def discover(body: LibraryQuery):
    if body.scope == "benchmark" and not (ROOT / "meta.json").exists():
        raise HTTPException(409, "请先运行 catalog.py 构建验证库")
    try:
        return engine.many(body.scope, body.query, body.k)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


class MomentQuery(Text):
    scope: Literal["local", "benchmark"] = "local"
    video_id: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")


@app.post("/api/moments")
def moments(body: MomentQuery):
    if body.scope == "benchmark" and not (ROOT / "meta.json").exists():
        raise HTTPException(409, "请先构建验证库")
    try:
        return engine.moments(body.scope, body.query, body.video_id)
    except KeyError as exc:
        raise HTTPException(404, "视频不存在") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/benchmarks")
def public_benchmarks():
    """The checked-in numerical release summary is independent of local reports."""
    summary = Path("benchmarks/summary.json")
    if not summary.is_file():
        raise HTTPException(404, "本版本未附发布汇总")
    return FileResponse(summary, media_type="application/json")


@app.get("/api/report")
def report():
    if not Path("results/report.json").is_file():
        raise HTTPException(
            409, "本机尚未生成定位实验报告。汇总数据请查阅 benchmarks/summary.json。"
        )
    return FileResponse("results/report.json")


@app.get("/api/cases")
def cases():
    if not Path("results/predictions.jsonl").is_file():
        raise HTTPException(409, "本机尚未生成定位预测。")

    def brief(c):
        return {
            **{k: c[k] for k in ("qid", "query", "duration", "relevant_windows")},
            "base": c["predictions"]["adaptive"][0][:2],
            "joint": c["predictions"]["joint-42"][0][:2],
            "iou": [c["iou"]["adaptive"], c["iou"]["joint-42"]],
        }

    with Path("results/predictions.jsonl").open(encoding="utf-8") as f:
        return [brief(json.loads(row)) for row in f]


class AgentQuery(Question):
    policy: Literal[
        "adaptive", "static", "ranked", "same", "switch", "uniform", "last", "legacy"
    ] = "adaptive"


@app.post("/api/agent")
def agent(body: AgentQuery):
    try:
        if body.policy == "legacy":
            return ask_video(engine, body.video_id, body.query, planner=body.planner)
        state = run_sync(engine, body.model_dump())
        if state["status"] == "needs_input":
            return invoke(app.state.reviews.submit, body.model_dump(), paused=state)
        return state
    except KeyError as e:
        raise HTTPException(404, "请先选择本地视频") from e
    except ModelUnavailable as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/api/sft")
def sft_report():
    root = Path("results/sft")
    try:
        report = json.loads((root / "report.json").read_bytes())
        report["fewshot"] = json.loads((root / "fewshot.json").read_bytes())["metrics"]
        logs = {
            k: [json.loads(s) for s in (root / f"{k}.jsonl").read_bytes().splitlines()]
            for k in report
        }
        if not all(
            [x["question"] for x in v] == [x["question"] for x in logs["base"]]
            for v in logs.values()
        ):
            raise HTTPException(409, "三组评测样本不一致")
        return {"metrics": report, "logs": logs}
    except (OSError, ValueError) as e:
        raise HTTPException(503, "请先完成微调和基线评测") from e


@app.get("/api/evidence")
def evidence_report():
    root = Path("results/evidence")
    try:
        return {
            name: json.loads((root / f"{name}.json").read_bytes())
            for name in ("budget", "retrieval", "catalog")
        }
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "请先生成跨视频重排和证据命中评测结果") from exc
