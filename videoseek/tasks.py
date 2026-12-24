"""Local checkpointed reviews. One service owns the SQLite database and the GPU worker."""

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy

from videoseek.choices import confirm
from videoseek.evidence import ACTIVE, StaleSource, create, guard, record, select_source
from videoseek.local_vlm import ModelUnavailable
from videoseek.review import Controller
from videoseek.video_agent import SLOTS

MAX_ACTIVE = 16
MAX_ATTEMPTS = 3
log = logging.getLogger("uvicorn.error")


def encoded(payload):
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def response(row):
    obj = json.loads(row["payload"])
    return {
        **obj,
        **{
            k: row[k]
            for k in (
                "task_id",
                "status",
                "version",
                "created",
                "updated",
                "wait_ms",
                "attempts",
            )
        },
    }


def saved(state):
    return encoded(
        {
            k: v
            for k, v in state.items()
            if k
            not in (
                "task_id",
                "version",
                "created",
                "updated",
                "wait_ms",
                "attempts",
                "outdated",
            )
        }
    )


def failure(exc):
    if isinstance(exc, StaleSource):
        return {"code": "source_changed", "message": str(exc), "retryable": False}
    if isinstance(exc, KeyError):
        return {
            "code": "not_found",
            "message": "来源不存在，请重新选择。",
            "retryable": False,
        }
    if isinstance(exc, ModelUnavailable):
        return {"code": "model", "message": str(exc), "retryable": True}
    if isinstance(exc, TimeoutError):
        return {
            "code": "timeout",
            "message": "推理超时，可从上一步继续。",
            "retryable": True,
        }
    if isinstance(exc, ValueError):
        return {"code": "invalid", "message": str(exc)[:220], "retryable": False}
    return {
        "code": "runtime",
        "message": "处理失败，请检查本地模型、文件和运行日志。",
        "retryable": True,
    }


class Reviews:
    def __init__(self, engine, controller=None):
        self.engine = engine
        self.jobs = engine.jobs
        self.controller = controller or Controller(engine)
        self.wake = threading.Event()
        self.stop = threading.Event()

    def setup(self):
        with self.jobs.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS reviews(
                 task_id TEXT PRIMARY KEY, status TEXT NOT NULL, payload TEXT NOT NULL,
                 version INTEGER NOT NULL, created REAL NOT NULL, updated REAL NOT NULL,
                 attempts INTEGER NOT NULL, wait_ms REAL NOT NULL DEFAULT 0,
                 request_key TEXT UNIQUE)""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS review_queue ON reviews(status,updated)"
            )
            # Under Queue.running's exclusive lock. Resume exactly the last committed step.
            db.execute(
                """UPDATE reviews SET status='queued', updated=?,version=version+1
                          WHERE status='running'""",
                (time.time(),),
            )

    @contextmanager
    def running(self):
        self.setup()
        self.stop.clear()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="review") as pool:
            pool.submit(self.loop)
            try:
                yield self
            finally:
                self.stop.set()
                self.wake.set()

    @staticmethod
    def capacity(db):
        n = db.execute(
            "SELECT count(*) FROM reviews WHERE status IN ('queued','running','needs_input')"
        ).fetchone()[0]
        if n >= MAX_ACTIVE:
            raise OverflowError("已有 16 个未完成问题，请先完成或取消任务。")

    def submit(self, request, request_key=None, *, paused=None):
        state = create(request) if paused is None else paused
        now = time.time()
        key = uuid.uuid4().hex
        with self.jobs.transaction() as db:
            if request_key:
                row = db.execute(
                    "SELECT * FROM reviews WHERE request_key=?", (request_key,)
                ).fetchone()
                if row:
                    original = response(row)
                    # Existing idempotency keys predate the optional text-only reader.
                    if {"screen_reader": "vlm", **original["request"]} != state[
                        "request"
                    ]:
                        raise ValueError("请求标识已用于另一个问题。")
                    return original
            self.capacity(db)
            db.execute(
                """INSERT INTO reviews(task_id,status,payload,version,created,updated,attempts,request_key)
                          VALUES(?,?,?,1,?,?,1,?)""",
                (key, state["status"], saved(state), now, now, request_key),
            )
        self.wake.set()
        return self.get(key)

    def get(self, key):
        with self.jobs.transaction(False) as db:
            row = db.execute("SELECT * FROM reviews WHERE task_id=?", (key,)).fetchone()
        if not row:
            raise KeyError(key)
        obj = response(row)
        stale = []
        for src in obj["sources"]:
            try:
                guard(self.engine, src)
            except (OSError, ValueError):
                stale.append(src["id"])
        obj["outdated"] = stale
        return obj

    def recent(self):
        with self.jobs.transaction(False) as db:
            # Unfinished work must remain discoverable even after a long stream of new jobs.
            rows = db.execute("""SELECT task_id, status,updated,created,attempts,version,
                               json_extract(payload,'$.question') AS question,
                               json_extract(payload,'$.stage') AS stage
                               FROM reviews ORDER BY status IN ('queued','running','needs_input') DESC,updated DESC
                               LIMIT 32""").fetchall()
        return [dict(row) for row in rows]

    def counts(self):
        with self.jobs.transaction(False) as db:
            return {
                r["status"]: r["n"]
                for r in db.execute(
                    "SELECT status,count(*) n FROM reviews GROUP BY status"
                )
            }

    def transition(self, key, action, source=None, version=None):
        with self.jobs.transaction() as db:
            row = db.execute("SELECT * FROM reviews WHERE task_id=?", (key,)).fetchone()
            if not row:
                raise KeyError(key)
            obj = response(row)
            if version is not None and version != obj["version"]:
                raise ValueError("任务已更新，请刷新状态。")
            if action == "resume":
                select_source(obj["sources"], source)
                confirm(obj, source)
                guard(self.engine, next(v for v in obj["sources"] if v["id"] == source))
            elif action == "cancel":
                if obj["status"] not in ACTIVE | {"needs_input"}:
                    raise ValueError("只能取消未完成的任务。")
                obj.update(
                    status="cancelled", stage="finished", answer="用户取消了本次问答。"
                )
                record(obj, "cancel")
            elif action == "retry":
                if (
                    obj["status"] != "failed"
                    or not obj.get("error", {}).get("retryable")
                    or obj["attempts"] >= MAX_ATTEMPTS
                ):
                    raise ValueError("当前任务不可重试。")
                self.capacity(db)
                obj.pop("error")
                obj.update(status="queued", attempts=obj["attempts"] + 1)
                record(obj, "retry", stage=obj["stage"])
            else:
                raise ValueError("未知操作")
            db.execute(
                """UPDATE reviews SET status=?,payload=?,updated=?,attempts=?,version=version+1
                          WHERE task_id=?""",
                (obj["status"], saved(obj), time.time(), obj["attempts"], key),
            )
        self.wake.set()
        return self.get(key)

    def claim(self):
        with self.jobs.transaction() as db:
            row = db.execute(
                "SELECT * FROM reviews WHERE status='queued' ORDER BY updated,rowid LIMIT 1"
            ).fetchone()
            if not row:
                return None
            now = time.time()
            obj = response(row)
            obj.update(
                status="running",
                version=obj["version"] + 1,
                wait_ms=round(
                    obj["wait_ms"] + max(0.0, now - row["updated"]) * 1000, 2
                ),
            )
            db.execute(
                """UPDATE reviews SET status='running',updated=?,wait_ms=?,version=? WHERE task_id=?""",
                (now, obj["wait_ms"], obj["version"], obj["task_id"]),
            )
            return obj

    def checkpoint(self, state):
        # Optimistic write: cancellation during an inference call wins the race.
        with self.jobs.transaction() as db:
            cur = db.execute(
                """UPDATE reviews SET payload=?,status=?,updated=?,version=version+1
                              WHERE task_id=? AND status='running' AND version=?""",
                (
                    saved(state),
                    state["status"],
                    time.time(),
                    state["task_id"],
                    state["version"],
                ),
            )
        state["version"] += 1
        return cur.rowcount == 1

    def process(self, state):
        while state["status"] in ACTIVE and not self.stop.is_set():
            previous = deepcopy(state)
            try:
                self.controller.step(state)
            except Exception as exc:
                problem = failure(exc)
                if previous["attempts"] >= MAX_ATTEMPTS:
                    problem["retryable"] = False
                if problem["code"] == "runtime":
                    log.exception("review step failed, task=%s", state["task_id"])
                # Retries start at the last committed step. Account separately for failed attempts.
                diff = {
                    k: round(v - previous["usage"].get(k, 0), 3)
                    for k, v in state["usage"].items()
                }
                previous.setdefault("failed_steps", []).append(
                    {
                        "stage": previous["stage"],
                        "ms": round(state["ms"] - previous["ms"], 2),
                        "usage": diff,
                    }
                )
                state = previous
                state.update(status="failed", error=problem)
                record(state, "failed", code=problem["code"], stage=state["stage"])
            if not self.checkpoint(state):
                return

    def loop(self):
        while not self.stop.is_set():
            try:
                # An idle poll must never reserve the only inference slot. Otherwise
                # back-to-back synchronous questions can receive spurious 429s.
                with self.jobs.transaction(False) as db:
                    pending = db.execute(
                        "SELECT 1 FROM reviews WHERE status='queued' LIMIT 1"
                    ).fetchone()
                if pending:
                    if not SLOTS.acquire(timeout=0.25):
                        continue
                    try:
                        item = self.claim()
                        if item:
                            self.process(item)
                            continue
                    finally:
                        SLOTS.release()
            except Exception:
                log.exception("review worker interrupted")
            self.wake.wait(1)
            self.wake.clear()
