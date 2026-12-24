"""Stateful source selection with durable LangGraph checkpoints and real MCP calls."""

import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import tracing_context
from mcp import Client, StdioServerParameters

from videoseek.evidence import select_source

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "source-review.sqlite"


def local_client():
    return Client(
        StdioServerParameters(
            command=sys.executable,
            args=["-X", "utf8", "-m", "workflows.server"],
            cwd=ROOT,
            env={"VIDEOSEEK_PORT": os.environ.get("VIDEOSEEK_PORT", "8732")},
        ),
        read_timeout_seconds=200,
    )


async def call(client, name, **arguments):
    result = await client.call_tool(name, arguments)
    if result.is_error or result.structured_content is None:
        raise RuntimeError(
            f"{name}: {getattr(result.content[0], 'text', 'tool failed') if result.content else 'tool failed'}"
        )
    return result.structured_content


class Session(TypedDict, total=False):
    query: str
    question: str
    confirm: bool
    hits: list[dict]
    video_id: str
    result: dict
    status: str


def workflow(client, store):
    async def search(state):
        items = await call(client, "search_videos", query=state["query"], k=3)
        return {
            "hits": items["hits"],
            "status": "candidates" if items["hits"] else "empty",
        }

    def next_step(state):
        if not state["hits"]:
            return END
        return "confirm" if len(state["hits"]) > 1 or state["confirm"] else "auto"

    def choose(state):
        # Keep side effects out of this node: LangGraph re-enters it on resume.
        options = state["hits"]
        index = interrupt(
            {"choices": options, "instruction": "选 1 至候选数，输入 0 取消。"}
        )
        if type(index) is not int or not 0 <= index <= len(options):
            raise ValueError("Invalid candidate")
        if index == 0:
            return {"status": "cancelled"}
        return {
            "video_id": select_source(options, options[index - 1]["id"]),
            "status": "chosen",
        }

    def auto(state):
        return {"video_id": state["hits"][0]["id"], "status": "chosen"}

    async def answer(state):
        out = await call(
            client, "ask_video", video_id=state["video_id"], question=state["question"]
        )
        return {"result": out, "status": out["status"]}

    graph = StateGraph(Session)
    graph.add_node("search", search)
    graph.add_node("confirm", choose)
    graph.add_node("auto", auto)
    graph.add_node("answer", answer)
    graph.add_edge(START, "search")
    graph.add_conditional_edges("search", next_step, ["auto", "confirm", END])
    graph.add_conditional_edges(
        "confirm",
        lambda s: END if s["status"] == "cancelled" else "answer",
        ["answer", END],
    )
    graph.add_edge("auto", "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=store)


async def execute(
    client, db, thread, operation, *, query="", question="", confirm=False, choice=None
):
    config = {"configurable": {"thread_id": thread}}
    db.parent.mkdir(exist_ok=True, parents=True)
    with tracing_context(enabled=False):
        async with AsyncSqliteSaver.from_conn_string(os.fspath(db)) as checkpoint:
            app = workflow(client, checkpoint)
            prev = await app.aget_state(config)
            if operation == "start":
                if prev.values:
                    raise ValueError("该任务已存在")
                payload = {"query": query, "question": question, "confirm": confirm}
            elif not prev.values:
                raise ValueError("找不到任务")
            elif operation == "resume":
                if prev.next != ("confirm",) or not prev.interrupts:
                    raise ValueError("任务没有等待确认")
                if type(choice) is not int or not 0 <= choice <= len(
                    prev.values["hits"]
                ):
                    raise ValueError("只能选择已保存的候选或输入 0 取消")
                payload = Command(resume=choice)
            elif operation == "retry":
                if not prev.next or prev.interrupts:
                    raise ValueError("没有可重试的中断节点")
                payload = None
            elif operation == "status":
                return {"thread": thread, **prev.values, "pending": list(prev.next)}
            else:
                raise ValueError("unknown operation")
            await app.ainvoke(payload, config=config)
            state = await app.aget_state(config)
            return {"thread": thread, **state.values, "pending": list(state.next)}


async def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="operation", required=True)
    start = cmds.add_parser("start")
    start.add_argument("query", help="English search phrase")
    start.add_argument("question", help="Chinese or English visual question")
    start.add_argument("--confirm", action="store_true")
    for mode in ("status", "resume", "retry"):
        sub = cmds.add_parser(mode)
        sub.add_argument("thread")
        if mode == "resume":
            sub.add_argument("choice", type=int)
    args = vars(parser.parse_args())
    thread = args.pop("thread", None) or uuid.uuid4().hex
    print("thread =", thread, flush=True)
    if args["operation"] == "status":
        out = await execute(None, DB, thread, **args)
    else:
        async with local_client() as client:
            out = await execute(client, DB, thread, **args)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(cli())
