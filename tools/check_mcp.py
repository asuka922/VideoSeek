"""Test four real tools and restore a paused graph after replacing both MCP and sqlite connections."""

import asyncio
import json
import tempfile
from pathlib import Path

import httpx

from workflows.review import call, execute, local_client

QUERY = "Chef makes pizza and cuts it up."


async def verify(db):
    async with httpx.AsyncClient(trust_env=False) as http:
        videos = (await http.get("http://127.0.0.1:8732/api/videos")).json()
    target = next(r["id"] for r in videos if r["name"] == "demo.mp4")
    async with local_client() as client:
        tools = (await client.list_tools()).tools
        names = sorted(t.name for t in tools)
        assert names == [
            "ask_video",
            "choose_answer",
            "locate_moments",
            "search_videos",
        ]
        assert all(t.annotations.read_only_hint and t.output_schema for t in tools)
        invalid = await client.call_tool(
            "locate_moments", {"video_id": "../invalid", "query": QUERY}
        )
        assert invalid.is_error
        start = await execute(
            client,
            db,
            "demo",
            "start",
            query=QUERY,
            question="Find: " + QUERY,
            confirm=True,
        )
        assert start["pending"] == ["confirm"]
        index = next(
            i for i, r in enumerate(start["hits"], start=1) if r["id"] == target
        )
        moments = await call(client, "locate_moments", video_id=target, query=QUERY)
        assert moments["moments"][0]["span"] == start["hits"][index - 1]["span"]
    restored = await execute(None, db, "demo", "status")
    assert restored["hits"] == start["hits"] and restored["pending"] == ["confirm"]
    async with local_client() as client:
        done = await execute(client, db, "demo", "resume", choice=index)
        assert not done["pending"] and done["result"]["status"] in (
            "answered",
            "abstained",
        )
        assert all(e["video_id"] == target for e in done["result"]["citations"])
        choice = await call(
            client,
            "choose_answer",
            video_id=target,
            question="What kind of place is shown?",
            options=["A market with food stalls", "A ski resort", "An underwater cave"],
            policy="risk",
        )
        assert choice["video_id"] == target
        try:
            await execute(client, db, "demo", "resume", choice=index)
        except ValueError:
            pass
        else:
            raise AssertionError("Repeated resume accepted")
    return {
        "tools": names,
        "schema_and_read_only": True,
        "invalid_id_blocked": True,
        "restored_after_reconnect": True,
        "repeat_resume_blocked": True,
        "candidate_span": moments["moments"][0]["span"],
        "open_answer": done["result"],
        "choice": choice,
    }


def main():
    with tempfile.TemporaryDirectory() as folder:
        report = asyncio.run(verify(Path(folder) / "test.sqlite"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    Path("results/qa/mcp.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
