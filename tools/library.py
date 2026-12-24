"""Offline maintenance of a single local index. Keep the input video and old index intact."""

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout

from videoseek import media, video
from videoseek.jobs import Queue, atomic


def original(row, key):
    path = Path(row["file"])
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != key:
            raise ValueError("原视频已改变，请将它作为新视频导入。")
    return path


def maintain(root, command, key=None):
    jobs = Queue(root)
    if command == "list":
        return [
            {
                "id": k,
                "name": v["name"],
                "version": v.get("index_version", "legacy"),
                "text": v.get("text_index", "none"),
            }
            for k, v in jobs.library().items()
        ]
    if not key or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("请提供视频的完整内容标识。")
    if not jobs.lib.is_dir():
        raise ValueError("找不到视频库。")
    meta = jobs.lib / (key + ".json")
    features = jobs.lib / (key + ".npy")
    archive = root / "index-history" / key
    hidden = archive / "removed.json"
    with FileLock(str(jobs.db) + ".lock", timeout=0):
        jobs.setup()
        job = jobs.get(key)
        if job and job["state"] in ("queued", "running"):
            raise ValueError("该视频仍在入库队列。")
        if command == "restore":
            if meta.exists() or not hidden.is_file() or not features.is_file():
                raise ValueError("没有可以恢复的记录，或该视频已重新入库。")
            obj = json.loads(hidden.read_bytes())
            if obj["id"] != key:
                raise ValueError("存档标识不匹配。")
            original(obj, key)
            hidden.replace(meta)
            # New revision invalidates tasks whose candidate snapshot predates removal.
            meta.touch()
        elif command == "remove":
            if not meta.is_file():
                raise ValueError("视频已移除或不存在。")
            archive.mkdir(parents=True, exist_ok=True)
            if hidden.exists():
                hidden.rename(archive / f"removed-{time.time_ns()}.json")
            meta.rename(hidden)
        elif command == "rebuild":
            row = jobs.entry(key)
            if not row:
                raise ValueError("找不到可用的旧索引。")
            path = original(row, key)
            before = path.stat()
            timeline = media.Timeline()
            matrix, seconds = video.extract(path, timeline)
            data = {
                **video.metadata(path, seconds, timeline),
                "id": key,
                "file": str(path.resolve()),
                "name": row["name"],
                "duration": seconds,
            }
            if (
                before.st_mtime_ns != path.stat().st_mtime_ns
                or before.st_size != path.stat().st_size
            ):
                raise ValueError("索引期间原视频发生变化。")
            backup = archive / str(time.time_ns())
            backup.mkdir(parents=True, exist_ok=False)
            for file in (meta, features):
                shutil.copy2(file, backup / file.name)
            try:
                atomic(features, lambda f: np.save(f, matrix))
                atomic(meta, lambda f: f.write(json.dumps(data).encode()))
            except Exception:
                for file in (features, meta):
                    shutil.copy2(backup / file.name, file)
                raise
        else:
            raise ValueError("未知操作。")
    return {"id": key, "operation": command, "visible": bool(jobs.entry(key))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("list", "rebuild", "remove", "restore"))
    p.add_argument("key", nargs="?")
    p.add_argument(
        "--root", type=Path, default=Path(os.getenv("VIDEOSEEK_HOME", "data"))
    )
    args = p.parse_args()
    try:
        print(json.dumps(maintain(**vars(args)), ensure_ascii=False, indent=2))
    except Timeout:
        p.error("请先关闭正在访问此库的本地服务。")
