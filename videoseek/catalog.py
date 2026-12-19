"""Two-stage retrieval: search pooled segments, localize only candidate videos."""

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from videoseek.features import records, unit

ROOT = Path("data/benchmark")


def pool(matrix, stride=5):
    starts = np.arange(0, len(matrix), stride)
    return unit(np.add.reduceat(matrix, starts, axis=0))


class Catalog:
    def __init__(self, ids, vectors, lengths, stride=5):
        self.ids = ids
        self.stride = stride
        self.vectors = vectors
        self.offsets = np.cumsum([0, *lengths[:-1]])
        self.lengths = np.asarray(lengths)
        if (
            len(ids) != len(lengths)
            or len(vectors) != sum(lengths)
            or min(lengths) <= 0
        ):
            raise ValueError("Inconsistent catalog")

    @classmethod
    def build(cls, items, stride=5):
        rows = [pool(matrix, stride) for matrix in items.values()]
        return cls(list(items), np.vstack(rows), list(map(len, rows)), stride)

    def candidates(self, text, k):
        scores = np.einsum("ij,j->i", self.vectors, text)
        best = np.maximum.reduceat(scores, self.offsets)
        order = np.argsort(-best, kind="stable")[:k]
        out = []
        for i in order:
            start = self.offsets[i]
            pos = np.argmax(scores[start : start + self.lengths[i]])
            out.append((self.ids[i], float(best[i]), int(pos) * self.stride * 2))
        return out


def export():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = records("val")
    ids = list(dict.fromkeys(r["vid"] for r in rows))
    with np.load("data/video.npz") as store:
        lengths = [len(store[key]) for key in ids]
        matrix = np.lib.format.open_memmap(
            ROOT / "clips.npy", mode="w+", shape=(sum(lengths), 512), dtype=np.float16
        )
        at = 0
        for key, n in zip(ids, lengths):
            matrix[at : at + n] = store[key]
            at += n
        matrix.flush()
    (ROOT / "meta.json").write_text(json.dumps({"ids": ids, "lengths": lengths}))
    bench = Benchmark()
    with np.load("data/text.npz") as t:
        queries = dict(zip(t["ids"], t["vectors"]))
    q = np.stack([queries[r["qid"]] for r in rows])
    target = np.array([bench.positions[r["vid"]] for r in rows])
    report = {
        "videos": len(ids),
        "queries": len(rows),
        "clips": sum(lengths),
        "vectors": len(bench.catalog.vectors),
    }
    # Each query has one designated source ID. Other valid matches may be unlabelled.
    import torch

    torch.set_num_threads(4)
    for name, cat in (
        (
            "global_mean",
            Catalog(
                ids,
                np.vstack([pool(bench.read(key), 75) for key in ids]),
                [1] * len(ids),
                75,
            ),
        ),
        ("segment_max", bench.catalog),
    ):
        ranks = []
        tic = time.perf_counter()
        keys = torch.from_numpy(cat.vectors)
        for chunk, idx in zip(torch.from_numpy(q).split(64), range(0, len(q), 64)):
            scores = np.maximum.reduceat((chunk @ keys.T).numpy(), cat.offsets, axis=1)
            order = np.argsort(-scores, axis=1, kind="stable")
            ranks.extend(
                np.argmax(order == target[idx : idx + len(chunk), None], axis=1) + 1
            )
        report[name] = {
            f"R@{k}": round(float(np.mean(np.array(ranks) <= k) * 100), 2)
            for k in (1, 5, 10)
        }
        report[name]["batch_seconds"] = round(time.perf_counter() - tic, 3)
    Path("results/catalog.json").write_text(json.dumps(report, indent=2))
    print(report)


class Benchmark:
    def __init__(self):
        meta = json.loads((ROOT / "meta.json").read_text())
        self.positions = {key: i for i, key in enumerate(meta["ids"])}
        self.cuts = np.cumsum([0, *meta["lengths"]])
        self.matrix = np.load(ROOT / "clips.npy", mmap_mode="r")
        rows = [pool(self.read(key)) for key in self.positions]
        self.catalog = Catalog(
            list(self.positions), np.vstack(rows), list(map(len, rows))
        )

    def read(self, key):
        i = self.positions[key]
        return unit(self.matrix[self.cuts[i] : self.cuts[i + 1]])


@lru_cache(maxsize=1)
def benchmark():
    return Benchmark()


if __name__ == "__main__":
    export()
