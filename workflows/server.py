"""An MCP stdio adapter. Only local inference is exposed; no files, uploads or benchmark labels."""

import os
from typing import Annotated, Literal

import httpx
from mcp.server import MCPServer
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field, model_validator

from videoseek.evidence import DEFAULT_PLANNER

server = MCPServer("VideoSeek")
READ = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, open_world_hint=False
)
WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, open_world_hint=False
)
PORT = int(os.environ.get("VIDEOSEEK_PORT", "8732"))
if not 1 <= PORT <= 65535:
    raise ValueError("Invalid loopback port")
BASE = f"http://127.0.0.1:{PORT}/api/"
ID = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
Query = Annotated[str, Field(min_length=1, max_length=320)]


class TimeRange(BaseModel):
    span: tuple[float, float]

    @model_validator(mode="after")
    def ordered(self):
        if not 0 <= self.span[0] < self.span[1]:
            raise ValueError("invalid time range")
        return self


class Hit(TimeRange):
    id: ID
    name: str


class Candidates(BaseModel):
    searched: int
    hits: list[Hit]


class Moments(BaseModel):
    video_id: ID
    duration: float
    moments: list[TimeRange]


class Citation(TimeRange):
    id: str | None = None
    video_id: ID
    frames: list[float]

    @model_validator(mode="after")
    def frames_in_range(self):
        if not self.frames or not all(
            self.span[0] - 0.2 <= t <= self.span[1] + 0.2 for t in self.frames
        ):
            raise ValueError("invalid frame times")
        return self


class Fact(BaseModel):
    text: str
    ref: str
    at: float | None = None
    label: str = ""


def validate_facts(facts, citations):
    by_ref = {v.id: v.frames for v in citations}
    for f in facts:
        if not f.text.strip() or f.ref not in by_ref or f.at not in by_ref[f.ref]:
            raise ValueError("Unobserved fact reference")


class Answer(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    citations: list[Citation]
    reviewed: int = Field(ge=0, le=5)
    facts: list[Fact] = Field(default_factory=list)
    planner: str | None = None
    effective_planner: str | None = None
    fallback: list[str] = Field(default_factory=list)
    partial_facts: list[Fact] = Field(default_factory=list)
    partial_citations: list[Citation] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_facts(self):
        validate_facts(self.facts, self.citations)
        validate_facts(self.partial_facts, self.partial_citations)
        if self.partial_facts and self.status != "abstained":
            raise ValueError("Partial facts must be presented as incomplete.")
        return self


class ReviewBound(BaseModel):
    candidate: int = Field(ge=0, le=3)
    margin: float = Field(ge=0, allow_inf_nan=False)
    bound: float = Field(ge=0, allow_inf_nan=False)
    skip: bool


class Choice(BaseModel):
    video_id: ID
    selected: int
    choice: str
    vlm_calls: Literal[1, 2]
    risk: float | None
    review_bound: ReviewBound | None = None


async def request(endpoint, payload, *, request_key=None):
    # The host and routes are owned by this adapter, never supplied by tool callers.
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=180) as client:
            res = (
                await client.get(BASE + endpoint)
                if payload is None
                else await client.post(
                    BASE + endpoint,
                    json=payload,
                    headers={"Idempotency-Key": request_key} if request_key else None,
                )
            )
            res.raise_for_status()
            return res.json()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        raise ValueError(
            {
                404: "Unknown video. Search the local library again.",
                409: "Conflicting request key, task or source version. Check the saved request before retrying.",
                422: "Invalid question or no matching local data.",
                429: "Service busy. Retry later.",
                503: "Model not ready.",
            }.get(code, "VideoSeek request failed.")
        ) from None
    except httpx.RequestError:
        raise ValueError(
            f"Local VideoSeek service unavailable. Start the service on port {PORT}."
        ) from None


@server.tool(annotations=READ)
async def search_videos(
    query: Query, k: Annotated[int, Field(ge=1, le=3)] = 3
) -> Candidates:
    """Find candidate videos in the user's local library using an English visual search phrase. Spans are proposals in seconds, not verified evidence."""
    data = await request("discover", {"query": query, "k": k, "scope": "local"})
    return Candidates.model_validate(data)


@server.tool(annotations=READ)
async def locate_moments(video_id: ID, query: Query) -> Moments:
    """Propose up to five time ranges in one previously retrieved video. Use a short English phrase."""
    data = await request("search", {"video_id": video_id, "query": query})
    return Moments(
        video_id=video_id,
        duration=data["duration"],
        moments=[TimeRange(span=v[:2]) for v in data["spans"][:5]],
    )


@server.tool(annotations=READ)
async def ask_video(video_id: ID, question: Query) -> Answer:
    """Answer a Chinese or English visual question about one video. Keep returned citations. Respect abstention."""
    data = await request(
        "agent", {"video_id": video_id, "query": question, "planner": DEFAULT_PLANNER}
    )
    out = Answer.model_validate(data)
    if (out.status == "answered") != bool(out.citations) or any(
        c.video_id != video_id for c in [*out.citations, *out.partial_citations]
    ):
        raise ValueError("Answer did not pass the evidence binding check.")
    return out


@server.tool(annotations=READ)
async def choose_answer(
    video_id: ID,
    question: Query,
    options: Annotated[list[str], Field(min_length=2, max_length=4)],
    policy: Literal["always", "risk", "bounded"] = "risk",
) -> Choice:
    """Answer an English short-video multiple choice question. The index is zero-based. Bounded mode skips review only if it cannot change the winning option."""
    data = await request(
        "quiz",
        {"video_id": video_id, "query": question, "options": options, "policy": policy},
    )
    if data["video_id"] != video_id or not 0 <= data["selected"] < len(options):
        raise ValueError("Invalid reply from video model.")
    result = Choice(choice=options[data["selected"]], **data)
    if policy == "bounded":
        check = result.review_bound
        if (
            check is None
            or check.candidate >= len(options)
            or check.skip != (result.vlm_calls == 1)
            or (
                check.skip
                and (check.margin <= check.bound or check.candidate != result.selected)
            )
        ):
            raise ValueError("Invalid review decision from video model.")
    return result


TaskID = Annotated[str, Field(pattern="^[a-f0-9]{32}$")]


class ReviewUsage(BaseModel):
    frames: int = Field(ge=0)
    visual_calls: int = Field(ge=0)
    text_calls: int = Field(ge=0)
    ocr_frames: int = Field(ge=0)
    ocr_cache_hits: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def measured_frames(self):
        if not self.ocr_cache_hits <= self.ocr_frames <= self.frames:
            raise ValueError("Inconsistent frame accounting")
        return self


class Review(BaseModel):
    task_id: TaskID
    version: int
    status: Literal[
        "queued",
        "running",
        "needs_input",
        "answered",
        "abstained",
        "cancelled",
        "failed",
    ]
    stage: str
    sources: list[Hit]
    usage: ReviewUsage | None = None
    outdated: list[ID] = Field(default_factory=list)
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    effective_planner: str | None = None
    fallback: list[str] = Field(default_factory=list)
    error: dict | None = None
    clarification: str | None = None
    partial_facts: list[Fact] = Field(default_factory=list)
    partial_citations: list[Citation] = Field(default_factory=list)

    @model_validator(mode="after")
    def check(self):
        if (self.status == "answered") != bool(self.citations):
            raise ValueError("Inconsistent evidence")
        if self.partial_facts and self.status != "abstained":
            raise ValueError("Partial facts must be presented as incomplete.")
        validate_facts(self.facts, self.citations)
        validate_facts(self.partial_facts, self.partial_citations)
        files = {c.video_id for c in [*self.citations, *self.partial_citations]}
        if len(files) > 1 or not files.issubset({h.id for h in self.sources}):
            raise ValueError("Unbound evidence")
        return self


@server.tool(annotations=WRITE)
async def start_review(
    question: Query,
    video_id: ID | None = None,
    budget: Literal[3, 6, 9] = 6,
    mode: Literal["auto", "screen", "visual"] = "auto",
    screen_reader: Literal["auto", "ocr", "vlm"] = "auto",
    request_key: Annotated[str, Field(pattern="^[a-zA-Z0-9_:-]{1,96}$")] | None = None,
) -> Review:
    """Queue a local question. Omit video_id to confirm a source from a snapshot.
    Use screen_reader='ocr' to check visible form text without generative inference.
    Set a unique request_key per intent. Reuse it only for an identical retry.
    """
    if screen_reader == "ocr":
        if mode == "visual":
            raise ValueError("OCR-only form verification requires screen mode.")
        mode = "screen"
    data = await request(
        "reviews",
        {
            "query": question,
            "video_id": video_id or "library",
            "budget": budget,
            "mode": mode,
            "screen_reader": screen_reader,
            "confirmation": "always",
            "planner": DEFAULT_PLANNER,
        },
        request_key=request_key,
    )
    return Review.model_validate(data)


@server.tool(annotations=READ)
async def read_review(task_id: TaskID) -> Review:
    """Read a saved task. Never present references in outdated as playable evidence."""
    return Review.model_validate(await request("reviews/" + task_id, None))


@server.tool(annotations=WRITE)
async def continue_review(
    task_id: TaskID,
    action: Literal["resume", "retry", "cancel"],
    video_id: ID | None = None,
    version: int | None = None,
) -> Review:
    """Resume only after user selection, with the exact ID and version from read_review. Retry or cancel explicitly."""
    if action == "resume" and (not video_id or not version):
        raise ValueError("Source and pending version are required")
    payload = {"video_id": video_id, "version": version} if action == "resume" else {}
    return Review.model_validate(await request(f"reviews/{task_id}/{action}", payload))


if __name__ == "__main__":
    server.run(transport="stdio")
