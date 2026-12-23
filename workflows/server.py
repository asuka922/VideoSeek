"""An MCP stdio adapter. Only local inference is exposed; no files, uploads or benchmark labels."""

from typing import Annotated, Literal

import httpx
from mcp.server import MCPServer
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field, model_validator

server = MCPServer("VideoSeek")
READ = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, open_world_hint=False
)
BASE = "http://127.0.0.1:8732/api/"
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
    video_id: ID
    frames: list[float]

    @model_validator(mode="after")
    def frames_in_range(self):
        if not self.frames or not all(
            self.span[0] - 0.2 <= t <= self.span[1] + 0.2 for t in self.frames
        ):
            raise ValueError("invalid frame times")
        return self


class Answer(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    citations: list[Citation]
    reviewed: int = Field(ge=0, le=5)


class Choice(BaseModel):
    video_id: ID
    selected: int
    choice: str
    vlm_calls: Literal[1, 2]
    risk: float | None


async def request(endpoint, payload):
    # The host and routes are owned by this adapter, never supplied by tool callers.
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=180) as client:
            res = await client.post(BASE + endpoint, json=payload)
            res.raise_for_status()
            return res.json()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        raise ValueError(
            {
                404: "Unknown video. Search the local library again.",
                422: "Invalid question or no matching local data.",
                429: "Service busy. Retry later.",
                503: "Model not ready.",
            }.get(code, "VideoSeek request failed.")
        ) from None
    except httpx.RequestError:
        raise ValueError(
            "Local VideoSeek service unavailable. Start the service on port 8732."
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
        "agent", {"video_id": video_id, "query": question, "planner": "hybrid"}
    )
    out = Answer.model_validate(data)
    if (out.status == "answered") != bool(out.citations) or any(
        c.video_id != video_id for c in out.citations
    ):
        raise ValueError("Answer did not pass the evidence binding check.")
    return out


@server.tool(annotations=READ)
async def choose_answer(
    video_id: ID,
    question: Query,
    options: Annotated[list[str], Field(min_length=2, max_length=4)],
    policy: Literal["always", "risk"] = "risk",
) -> Choice:
    """Answer an English short-video multiple choice question. The index is zero-based. Risk mode can skip the second VLM call."""
    data = await request(
        "quiz",
        {"video_id": video_id, "query": question, "options": options, "policy": policy},
    )
    if data["video_id"] != video_id or not 0 <= data["selected"] < len(options):
        raise ValueError("Invalid reply from video model.")
    return Choice(choice=options[data["selected"]], **data)


if __name__ == "__main__":
    server.run(transport="stdio")
