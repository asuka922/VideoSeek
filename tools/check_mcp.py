"""Test local MCP tools and restore a paused graph across connections."""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

import httpx

from workflows.review import call, execute, local_client

QUERY = "Chef makes pizza and cuts it up."


async def settled(client, key):
    for _ in range(700):
        value = await call(client, "read_review", task_id=key)
        if value["status"] not in ("queued", "running"):
            return value
        await asyncio.sleep(0.2)
    raise TimeoutError("review did not settle")


async def verify(db):
    async with httpx.AsyncClient(trust_env=False) as http:
        port = int(os.environ.get("VIDEOSEEK_PORT", "8732"))
        videos = (await http.get(f"http://127.0.0.1:{port}/api/videos")).json()
    target = next(r["id"] for r in videos if r["name"] == "demo.mp4")
    async with local_client() as client:
        tools = (await client.list_tools()).tools
        names = sorted(t.name for t in tools)
        assert names == [
            "ask_video",
            "choose_answer",
            "continue_review",
            "locate_moments",
            "read_review",
            "search_videos",
            "start_review",
        ]
        assert all(t.output_schema for t in tools)
        assert {t.name for t in tools if not t.annotations.read_only_hint} == {
            "start_review",
            "continue_review",
        }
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
            policy="bounded",
        )
        assert choice["video_id"] == target
        assert choice["review_bound"]["skip"] == (choice["vlm_calls"] == 1)
        try:
            await execute(client, db, "demo", "resume", choice=index)
        except ValueError:
            pass
        else:
            raise AssertionError("Repeated resume accepted")
        pending = await call(
            client, "start_review", question="画面里的人是怎么处理面饼的？"
        )
        key = pending["task_id"]
        selected = await settled(client, key)
        assert selected["status"] == "needs_input"
        assert target in [v["id"] for v in selected["sources"]]
    async with local_client() as client:
        latest = await call(client, "read_review", task_id=key)
        assert latest == selected
        args = {
            "task_id": key,
            "action": "resume",
            "version": selected["version"],
            "video_id": target,
        }
        await call(client, "continue_review", **args)
        duplicate = await client.call_tool("continue_review", args)
        assert duplicate.is_error
        finished = await settled(client, key)
        assert finished["status"] == "answered" and finished["facts"]
        assert all(v["video_id"] == target for v in finished["citations"])
    return {
        "task_resume": {
            "status": finished["status"],
            "reconnected": True,
            "duplicate_rejected": True,
            "facts": len(finished["facts"]),
        },
        "tools": names,
        "schema_and_read_only": True,
        "invalid_id_blocked": True,
        "restored_after_reconnect": True,
        "repeat_resume_blocked": True,
        "candidate_span": moments["moments"][0]["span"],
        "open_answer": done["result"],
        "choice": choice,
    }


async def verify_recording(ids):
    from tools.showcase import CHANGE, CUT, FULL, RESULT

    params = {
        "question": CHANGE,
        "mode": "screen",
        "screen_reader": "ocr",
        "request_key": "check-1",
    }
    async with local_client() as client:
        tools = (await client.list_tools()).tools
        schema = next(t for t in tools if t.name == "start_review")
        assert set(params) <= set(schema.input_schema["properties"])
        assert "usage" in schema.output_schema["properties"]
        started = await call(client, "start_review", **params)
        key = started["task_id"]
        pending = await settled(client, key)
        assert pending["status"] == "needs_input" and pending["usage"]["frames"] == 0
        assert {r["id"] for r in pending["sources"]} == set(ids.values())
    async with local_client() as client:
        again = await call(client, "start_review", **params)
        assert again["task_id"] == key and again["version"] == pending["version"]
        conflict = await client.call_tool(
            "start_review", {**params, "question": RESULT}
        )
        assert conflict.is_error
        decision = {
            "task_id": key,
            "action": "resume",
            "video_id": ids[FULL],
            "version": pending["version"],
        }
        await call(client, "continue_review", **decision)
        duplicate = await client.call_tool("continue_review", decision)
        assert duplicate.is_error
        done = await settled(client, key)
        assert done["status"] == "answered"
        assert [f["text"] for f in done["facts"]] == ["周一下午", "周三上午"]
        times = [f["at"] for f in done["facts"]]
        assert 4 <= times[0] < 10 <= times[1] < 16
        assert all(c["video_id"] == ids[FULL] for c in done["citations"])
        for f in done["facts"]:
            assert any(
                c["id"] == f["ref"] and f["at"] in c["frames"]
                for c in done["citations"]
            )
        cut = await call(
            client,
            "start_review",
            question=RESULT,
            video_id=ids[CUT],
            screen_reader="ocr",
        )
        missing = await settled(client, cut["task_id"])
        assert missing["status"] == "abstained" and not missing["citations"]
        for item in (done, missing):
            usage = item["usage"]
            assert 0 < usage["frames"] == usage["ocr_frames"] <= 6
            assert usage["visual_calls"] == usage["text_calls"] == 0
    return {
        "task_resume": {
            "status": done["status"],
            "reconnected": True,
            "duplicate_rejected": True,
            "same_key_same_task": True,
            "conflict_rejected": True,
            "times": times,
        },
        "usage": done["usage"],
        "truncated": missing["status"],
        "tools": len(tools),
    }


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--isolated",
        action="store_true",
        help="start a private loopback service with the existing public demo",
    )
    mode.add_argument(
        "--showcase",
        type=Path,
        help="test the OCR path on an isolated pair of local demo recordings",
    )
    p.add_argument("--output", type=Path, default=Path("results/qa/mcp.json"))
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("choose a fresh --output for this run")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        if args.showcase:
            from tools.http_lab import live
            from tools.showcase import prepare

            home, ids = prepare(args.showcase, home=root)
            os.environ["VIDEOSEEK_HOME"] = str(home.resolve())
            from videoseek.app import app

            app.state.showcase = True
            with live(app) as (_, url):
                os.environ["VIDEOSEEK_PORT"] = url.rsplit(":", 1)[1]
                report = asyncio.run(verify_recording(ids))
        elif args.isolated:
            import shutil

            from tools.check_agent import KEY
            from tools.http_lab import live

            os.environ["VIDEOSEEK_HOME"] = str(root)
            from videoseek.app import app

            (root / "library").mkdir()
            for ext in (".json", ".npy"):
                shutil.copy2(
                    Path("data/library") / (KEY + ext), root / "library" / (KEY + ext)
                )
            with live(app) as (_, url):
                os.environ["VIDEOSEEK_PORT"] = url.rsplit(":", 1)[1]
                report = asyncio.run(verify(root / "test.sqlite"))
        else:
            report = asyncio.run(verify(root / "test.sqlite"))
    print(json.dumps(report["task_resume"], ensure_ascii=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        print(json.dumps(report, ensure_ascii=False, indent=2), file=f)


if __name__ == "__main__":
    main()
