"""Prepare frozen CLIP representations. This step never reads labels or answers."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from qa.next_infer import lines, load_inputs
from qa.point_runtime import variants
from videoseek.assets import sha
from videoseek.features import encode_text
from videoseek.jobs import Queue


def prepare(folder, text_only=False):
    start = time.monotonic()
    sources, rows = load_inputs(folder)
    cache = folder / "query.npz"
    if not cache.exists():
        phrases = [s for r in rows for s in variants(r["question"], r["options"])]
        vectors = np.vstack(
            [encode_text(phrases[i : i + 48]) for i in range(0, len(phrases), 48)]
        )
        with cache.open("xb") as file:
            np.savez(
                file,
                ids=[r["id"] for r in rows],
                text=vectors.reshape(len(rows), 6, -1),
                inputs=sha(folder / "inputs.jsonl"),
                encoder=sha(Path("models/text.onnx")),
            )
    print("text features", len(rows), round(time.monotonic() - start, 1), flush=True)
    if text_only:
        return
    from tools.screen_eval import index

    jobs = index(folder)
    if set(jobs.library()) != {v["silent_hash"] for v in sources.values()}:
        raise ValueError("unexpected sources in index")
    print("seconds", round(time.monotonic() - start, 2), flush=True)


class Bank:
    def __init__(self, folder):
        self.folder = folder
        self.jobs = Queue(folder / "home-pts")
        manifest = json.loads((folder / "manifest.json").read_bytes())
        for key in ("sources", "inputs"):
            if sha(folder / (key + ".jsonl")) != manifest[key]:
                raise ValueError("inconsistent feature manifest")
        self.records = {r["video"]: r for r in lines(folder / "sources.jsonl")}
        self.rows = lines(folder / "inputs.jsonl")
        if (
            len(self.records) != manifest["n"]
            or len(self.rows) != manifest["questions"]
        ):
            raise ValueError("incomplete feature bank")
        with np.load(folder / "query.npz", allow_pickle=False) as npz:
            if (
                str(npz["inputs"]) != sha(folder / "inputs.jsonl")
                or str(npz["encoder"]) != sha(Path("models/text.onnx"))
                or [r["id"] for r in self.rows] != npz["ids"].tolist()
            ):
                raise ValueError("stale query features")
            self.vectors = npz["text"]
        self.names = sorted(self.records)
        self.mapping = {self.records[key]["silent_hash"]: key for key in self.names}
        self.features = {
            k: np.load(
                self.jobs.lib / (self.records[k]["silent_hash"] + ".npy"),
                allow_pickle=False,
            )
            for k in self.names
        }
        self.seconds = {k: float(self.records[k]["seconds"]) for k in self.names}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--text-only", action="store_true")
    prepare(**vars(p.parse_args()))
