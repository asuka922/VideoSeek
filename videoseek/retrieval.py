"""Bounded inference and request coalescing for local search."""

import time
from collections import Counter, OrderedDict, deque
from concurrent.futures import Future
from functools import lru_cache
from threading import BoundedSemaphore, Lock

import numpy as np

from videoseek.catalog import Catalog, benchmark
from videoseek.features import encode_text
from videoseek.rerank import shortlist
from videoseek.video import localizer, search


class Busy(Exception):
    pass


class FlightCache:
    def __init__(self, capacity=128, parallel=2):
        self.capacity = capacity
        self.gate = BoundedSemaphore(parallel)
        self.lock = Lock()
        self.pending = {}
        self.results = OrderedDict()
        self.stats = Counter()
        self.latencies = deque(maxlen=500)

    def run(self, key, produce):
        start = time.perf_counter()
        with self.lock:
            if key in self.results:
                self.results.move_to_end(key)
                out = self.results[key]
                state = "hit"
            elif key in self.pending:
                f = self.pending[key]
                state = "joined"
            else:
                if len(self.pending) >= 8:
                    self.stats["rejected"] += 1
                    raise Busy()
                f = self.pending[key] = Future()
                state = "miss"
            self.stats[state] += 1
        if state == "miss":
            try:
                with self.gate:
                    out = produce()
            except BaseException as e:
                f.set_exception(e)
                with self.lock:
                    self.pending.pop(key)
                    self.stats["failed"] += 1
                raise
            with self.lock:
                self.results[key] = out
                if len(self.results) > self.capacity:
                    self.results.popitem(last=False)
                self.pending.pop(key)
            f.set_result(out)
        elif state == "joined":
            out = f.result()
        ms = (time.perf_counter() - start) * 1000
        with self.lock:
            self.latencies.append(ms)
        return {**out, "cache": state, "ms": round(ms, 2)}

    def snapshot(self):
        with self.lock:
            return {
                **self.stats,
                "pending": len(self.pending),
                "entries": len(self.results),
                "recent_ms_p50_p95": np.percentile(
                    list(self.latencies) or [0], [50, 95]
                )
                .round(2)
                .tolist(),
            }


class Engine:
    def __init__(self, jobs):
        from videoseek.screen import FrameText

        self.jobs = jobs
        self.frame_text = FrameText()
        self.cache = FlightCache()
        self.model = None
        self.init = Lock()
        self.local = lru_cache(maxsize=1)(self._catalog)
        self.moment_index = lru_cache(maxsize=1)(self._moment_index)

    def runtime(self):
        with self.init:
            if self.model is None:
                self.model = localizer()
            return self.model

    def version(self, key):
        lib = self.jobs.lib
        return tuple(
            (s.st_mtime_ns, s.st_size)
            for s in ((lib / (key + ext)).stat() for ext in (".npy", ".json"))
        )

    def matrix(self, key):
        return np.load(self.jobs.lib / (key + ".npy"), mmap_mode="r")

    def _catalog(self, revision):
        return Catalog.build({key: self.matrix(key) for key, _ in revision})

    def _moment_index(self, revision):
        from localization.selector_index import dual_index

        return dual_index(
            {key: self.matrix(key) for key, _ in revision}, self.local(revision)
        )

    def moments(self, scope, query, video_id=None, *, allowed_ids=None):
        from videoseek.moments import make_pool

        if allowed_ids is not None and (scope != "local" or video_id):
            raise ValueError("指定候选仅适用于本地视频库")
        if scope not in ("local", "benchmark") or (scope != "local" and video_id):
            raise ValueError("检索范围与指定来源不一致")
        if video_id:
            entry = self.jobs.entry(video_id)
            if not entry:
                raise KeyError(video_id)
            lib = {video_id: entry}
        else:
            lib = self.jobs.library() if scope == "local" else {}
            if allowed_ids is not None:
                lib = {k: lib[k] for k in allowed_ids if k in lib}
        if scope == "local" and not lib:
            raise ValueError("本地库为空，请先导入视频")
        revision = tuple((key, self.version(key)) for key in lib)
        return self.cache.run(
            ("moments", scope, revision, query),
            lambda: make_pool(self, lib, revision, scope, query),
        )

    def one(self, key, query):
        obj = self.jobs.entry(key)
        if not obj:
            raise KeyError(key)
        return self.cache.run(
            ("one", key, self.version(key), query),
            lambda: search(self.matrix(key), query, *self.runtime(), obj["duration"]),
        )

    def many(self, scope, query, k):
        lib = self.jobs.library() if scope == "local" else {}
        if scope == "local" and not lib:
            raise ValueError("本地库为空，请先导入视频")
        revision = tuple((key, self.version(key)) for key in lib)

        def produce():
            model, param = self.runtime()
            if scope == "local":
                cat = self.local(revision)
                read = self.matrix
            else:
                bench = benchmark()
                cat = bench.catalog
                read = bench.read
            t0 = time.perf_counter()
            text = encode_text([query])[0]
            t1 = time.perf_counter()
            top = shortlist(cat, text, read, k)
            t2 = time.perf_counter()
            hits = []
            for (key, sim, anchor), rank_score in top:
                matrix = read(key)
                duration = lib[key]["duration"] if lib else len(matrix) * 2
                result = search(matrix, query, model, param, duration, text=text)
                hits.append(
                    {
                        "id": key,
                        "name": lib[key]["name"] if lib else key,
                        "anchor": anchor,
                        "rank_score": round(rank_score, 5)
                        if rank_score is not None
                        else None,
                        "cosine": round(sim, 5),
                        "span": result["spans"][0][:2],
                    }
                )
            t3 = time.perf_counter()
            return {
                "scope": scope,
                "searched": len(cat.ids),
                "hits": hits,
                "compute_ms": {
                    "text": round(1000 * (t1 - t0), 2),
                    "recall": round(1000 * (t2 - t1), 2),
                    "locate": round(1000 * (t3 - t2), 2),
                },
            }

        return self.cache.run(("many", scope, revision, query, k), produce)
