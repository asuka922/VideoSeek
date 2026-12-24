"""One local worker, durable jobs, and content-addressed media."""

import hashlib
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from filelock import FileLock

from videoseek import video

log = logging.getLogger("uvicorn.error")
LIMIT = 256 * 1024 * 1024


def atomic(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class Queue:
    def __init__(self, root):
        self.root = root
        self.lib = root / "library"
        self.media = root / "uploads"
        self.db = root / "jobs.sqlite3"
        self.stop = threading.Event()
        self.wake = threading.Event()

    @contextmanager
    def transaction(self, write=True):
        db = sqlite3.connect(self.db, timeout=8)
        db.row_factory = sqlite3.Row
        try:
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def setup(self):
        self.lib.mkdir(parents=True, exist_ok=True)
        self.media.mkdir(exist_ok=True)
        with self.transaction(False) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs(
              id TEXT PRIMARY KEY, name TEXT NOT NULL,
              state TEXT NOT NULL, attempts INTEGER DEFAULT 0,
              created REAL, updated REAL, error TEXT)""")
            # Called only by the exclusive service owner, before worker startup.
            db.execute(
                "UPDATE jobs SET state='queued',updated=? WHERE state='running'",
                (time.time(),),
            )

    @contextmanager
    def running(self):
        self.root.mkdir(exist_ok=True, parents=True)
        with FileLock(str(self.db) + ".lock", timeout=0):
            self.setup()
            self.stop.clear()
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(self.loop)
                try:
                    yield
                finally:
                    self.stop.set()
                    self.wake.set()

    def entry(self, key):
        meta = self.lib / (key + ".json")
        if not meta.exists() or not meta.with_suffix(".npy").exists():
            return None
        obj = json.loads(meta.read_text(encoding="utf8"))
        if obj["id"] != key or not Path(obj["file"]).is_file():
            return None
        return obj

    def library(self):
        return {
            p.stem: e
            for p in sorted(self.lib.glob("*.json"))
            if (e := self.entry(p.stem))
        }

    def get(self, key):
        with self.transaction(False) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
            return dict(row) if row else None

    def recent(self):
        with self.transaction(False) as db:
            return [
                dict(r)
                for r in db.execute("SELECT * FROM jobs ORDER BY updated DESC LIMIT 25")
            ]

    def submit(self, source, name):
        name = Path(name.replace("\\", "/")).name[:180]
        if not name.lower().endswith(".mp4"):
            raise ValueError("请选择 MP4 视频")
        with tempfile.NamedTemporaryFile(
            dir=self.media, suffix=".part", delete=False
        ) as f:
            tmp = Path(f.name)
        try:
            h = hashlib.sha256()
            with tmp.open("wb") as out:
                while data := source.read(1024 * 1024):
                    if out.tell() + len(data) > LIMIT:
                        raise ValueError("文件超过 256 MiB")
                    h.update(data)
                    out.write(data)
                if not out.tell():
                    raise ValueError("文件为空")
            key = h.hexdigest()
            now = time.time()
            with self.transaction() as db:
                existing = db.execute(
                    "SELECT state FROM jobs WHERE id=?", (key,)
                ).fetchone()
                ready = self.entry(key) is not None
                reuse = bool(existing) or ready
                if existing is None or (existing["state"] == "done" and not ready):
                    if not ready:
                        if (
                            db.execute(
                                "SELECT count(*) FROM jobs WHERE state IN ('queued','running')"
                            ).fetchone()[0]
                            >= 32
                        ):
                            raise OverflowError("已有 32 个未完成任务，请稍后重试")
                        tmp.replace(self.media / (key + ".mp4"))
                    db.execute(
                        """INSERT INTO jobs(id,name,state,created,updated) VALUES(?,?,?,?,?)
                        ON CONFLICT(id) DO UPDATE SET state=excluded.state, updated=excluded.updated,error=NULL""",
                        (key, name, "done" if ready else "queued", now, now),
                    )
                    reuse = ready
            self.wake.set()
            return {**self.get(key), "reused": reuse}
        finally:
            tmp.unlink(missing_ok=True)

    def retry(self, key):
        with self.transaction() as db:
            if (
                db.execute(
                    "SELECT count(*) FROM jobs WHERE state IN ('queued','running')"
                ).fetchone()[0]
                >= 32
            ):
                raise OverflowError("队列已满")
            cur = db.execute(
                "UPDATE jobs SET state='queued',updated=?,error=NULL WHERE id=? AND state='failed'",
                (time.time(), key),
            )
            if not cur.rowcount:
                raise ValueError("只有失败任务可重试")
        self.wake.set()
        return self.get(key)

    def claim(self):
        with self.transaction() as db:
            r = db.execute(
                "SELECT * FROM jobs WHERE state='queued' ORDER BY updated LIMIT 1"
            ).fetchone()
            if not r:
                return None
            db.execute(
                "UPDATE jobs SET state='running',attempts=attempts+1,updated=? WHERE id=?",
                (time.time(), r["id"]),
            )
            return dict(r)

    def process(self, job):
        key = job["id"]
        error = None
        try:
            if not self.entry(key):
                path = self.media / (key + ".mp4")
                timeline = video.media.Timeline()
                matrix, duration = video.extract(path, timeline)
                entry = {
                    **video.metadata(path, duration, timeline),
                    "id": key,
                    "duration": duration,
                    "file": str(path.resolve()),
                    "name": job["name"],
                }
                atomic(self.lib / (key + ".npy"), lambda f: np.save(f, matrix))
                # The JSON manifest is the visibility marker for readers.
                atomic(
                    self.lib / (key + ".json"),
                    lambda f: f.write(json.dumps(entry).encode()),
                )
        except Exception as exc:
            log.exception("index failed id=%s error=%s", key, type(exc).__name__)
            error = (
                "视频解码失败，请检查文件"
                if isinstance(exc, ValueError)
                else "索引异常，请检查模型和磁盘后重试"
            )
        with self.transaction() as db:
            db.execute(
                "UPDATE jobs SET state=?,updated=?,error=? WHERE id=?",
                ("failed" if error else "done", time.time(), error, key),
            )

    def loop(self):
        while not self.stop.is_set():
            try:
                job = self.claim()
                if job:
                    self.process(job)
                    continue
            except Exception:
                log.exception("index worker interrupted")
                time.sleep(1)
            self.wake.wait(2)
            self.wake.clear()
