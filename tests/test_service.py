import io
import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from videoseek.catalog import Catalog
from videoseek.jobs import Queue
from videoseek.retrieval import Busy, Engine, FlightCache


class ServiceTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.jobs = Queue(Path(root.name))
        self.jobs.setup()

    def submit(self, i=0, data=b"video"):
        return self.jobs.submit(io.BytesIO(data), str(i) + ".mp4")

    def test_parallel_idempotent_submission_and_claim(self):
        with ThreadPoolExecutor(8) as pool:
            tasks = list(pool.map(self.submit, range(8)))
            claimed = list(pool.map(lambda _: self.jobs.claim(), range(8)))
        self.assertEqual(sum(not t["reused"] for t in tasks), 1)
        self.assertEqual(len(self.jobs.recent()), 1)
        self.assertEqual(sum(x is not None for x in claimed), 1)
        self.assertEqual(len(list(self.jobs.media.iterdir())), 1)

    def test_restart_retry_and_publication(self):
        key = self.submit()["id"]
        self.jobs.claim()
        self.jobs.setup()
        self.assertEqual(self.jobs.get(key)["state"], "queued")
        with (
            self.assertLogs("uvicorn.error"),
            patch("videoseek.video.extract", side_effect=ValueError),
        ):
            self.jobs.process(self.jobs.claim())
        self.assertIsNone(self.jobs.entry(key))
        self.assertEqual(self.jobs.get(key)["state"], "failed")
        self.jobs.retry(key)
        with patch("videoseek.video.extract", return_value=(np.ones((5, 512)), 10.0)):
            self.jobs.process(self.jobs.claim())
        self.assertEqual(self.jobs.get(key)["state"], "done")
        self.assertEqual(self.jobs.entry(key)["duration"], 10)
        self.assertTrue(self.submit()["reused"])
        with self.assertRaises(ValueError):
            self.jobs.retry(key)

    def test_restart_after_manifest(self):
        key = self.submit()["id"]
        self.jobs.claim()
        np.save(self.jobs.lib / (key + ".npy"), np.ones((2, 512)))
        self.assertIsNone(self.jobs.entry(key))
        (self.jobs.lib / (key + ".json")).write_text(
            json.dumps({"id": key, "file": str(self.jobs.media / (key + ".mp4"))})
        )
        self.jobs.setup()
        with patch("videoseek.video.extract") as extract:
            self.jobs.process(self.jobs.claim())
            extract.assert_not_called()
        self.assertEqual(self.jobs.get(key)["state"], "done")

    def test_queue_bound(self):
        for i in range(32):
            self.submit(i, str(i).encode())
        with self.assertRaises(OverflowError):
            self.submit()
        self.assertTrue(self.submit(data=b"1")["reused"])
        self.assertEqual(len(list(self.jobs.media.iterdir())), 32)

    def test_cache_eviction_and_failure(self):
        c = FlightCache(capacity=1)
        with self.assertRaises(ValueError):
            c.run("a", lambda: int("x"))
        self.assertEqual(c.run("a", dict)["cache"], "miss")
        self.assertEqual(c.run("a", dict)["cache"], "hit")
        c.run("b", dict)
        self.assertEqual(c.run("a", dict)["cache"], "miss")

    def test_join_and_backpressure(self):
        c = FlightCache()
        event = threading.Event()

        def wait():
            event.wait(4)
            return {"value": 1}

        with ThreadPoolExecutor(9) as pool:
            futures = [pool.submit(c.run, str(i), wait) for i in range(8)]
            extra = pool.submit(c.run, "0", wait)
            start = time.monotonic()
            while not c.snapshot().get("joined") or c.snapshot()["pending"] != 8:
                if time.monotonic() - start > 2:
                    self.fail("tasks were not admitted")
                time.sleep(0.01)
            try:
                with self.assertRaises(Busy):
                    c.run("9", wait)
            finally:
                event.set()
            vals = [f.result()["cache"] for f in futures + [extra]]
            self.assertEqual(vals.count("joined"), 1)
            self.assertEqual(c.snapshot()["pending"], 0)

    def test_variable_lengths(self):
        cat = Catalog.build(
            {
                "a": np.array([[0.0, 1.0]] * 5 + [[1.0, 0.0]]),
                "b": np.array([[0.5, 0.5]]),
            }
        )
        top = cat.candidates(np.array([1, 0]), 5)
        self.assertEqual((top[0][0], top[0][2]), ("a", 10))
        self.assertEqual(len(top), 2)

    def test_library_revision_changes_cache(self):
        eng = Engine(self.jobs)
        eng.model = (None, 1)
        with (
            patch("videoseek.video.extract", return_value=(np.ones((2, 512)), 4.0)),
            patch("videoseek.retrieval.encode_text", return_value=np.ones((1, 512))),
            patch(
                "videoseek.retrieval.search",
                new=lambda *args, **kwargs: {"spans": [[0, 4, 1]]},
            ),
        ):
            for size in (1, 2):
                self.submit(data=bytes([size]))
                self.jobs.process(self.jobs.claim())
                result = eng.many("local", "abc", 5)
                self.assertEqual(result["searched"], size)
                self.assertEqual(result["cache"], "miss")
                self.assertEqual(eng.many("local", "abc", 5)["cache"], "hit")
