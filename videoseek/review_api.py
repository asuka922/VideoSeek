"""Durable local review API. Mutations use the current task version or fail atomically."""

from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi import Path as Param
from pydantic import BaseModel, Field

from videoseek.evidence import ID_PATTERN, Question

TaskID = Annotated[str, Param(pattern="^[a-f0-9]{32}$")]
IdempotencyKey = Annotated[
    str | None, Header(alias="Idempotency-Key", pattern="^[a-zA-Z0-9_:-]{1,96}$")
]
routes = APIRouter(prefix="/api/reviews", tags=["reviews"])


class Resume(BaseModel):
    video_id: str = Field(pattern=ID_PATTERN)
    version: int = Field(ge=1)


def invoke(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(404, "找不到问答任务") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except OverflowError as exc:
        raise HTTPException(429, str(exc), headers={"Retry-After": "1"}) from exc


@routes.post("", status_code=202)
def submit(request: Request, body: Question, request_key: IdempotencyKey = None):
    return invoke(request.app.state.reviews.submit, body, request_key)


@routes.get("")
def recent(request: Request):
    return request.app.state.reviews.recent()


@routes.get("/{key}")
def read(request: Request, key: TaskID):
    return invoke(request.app.state.reviews.get, key)


@routes.post("/{key}/resume", status_code=202)
def resume(request: Request, key: TaskID, body: Resume):
    return invoke(
        request.app.state.reviews.transition, key, "resume", body.video_id, body.version
    )


@routes.post("/{key}/cancel")
def cancel(request: Request, key: TaskID):
    return invoke(request.app.state.reviews.transition, key, "cancel")


@routes.post("/{key}/retry", status_code=202)
def retry(request: Request, key: TaskID):
    return invoke(request.app.state.reviews.transition, key, "retry")
