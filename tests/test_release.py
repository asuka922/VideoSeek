"""Launch, sample isolation and publication invariants. No browser, runner or weights required."""

import hashlib
import json
import shutil
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests

from tools import export_metrics, launch, screen_eval, showcase
from videoseek.jobs import Queue


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_browser_opens_only_for_a_matching_service(self):
        for port in [0, 65536]:
            with self.assertRaises(ValueError):
                launch.address(port)
        with (
            patch("tools.launch.requests.Session.get") as get,
            patch("tools.launch.webbrowser.open_new_tab") as show,
        ):
            get.side_effect = requests.ConnectionError()
            self.assertFalse(launch.reuse(8733, True))
            get.side_effect = requests.ReadTimeout()
            with self.assertRaises(RuntimeError):
                launch.reuse(8733, True)
            get.side_effect = None
            response = get.return_value
            response.status_code = 200
            for payload in [
                [],
                {},
                {"service": "VideoSeek", "showcase": False},
                {"showcase": True},
            ]:
                response.json.return_value = payload
                with self.assertRaises(RuntimeError):
                    launch.reuse(8733, True)
            response.json.return_value = {"service": "VideoSeek", "showcase": True}
            response.status_code = 302
            with self.assertRaises(RuntimeError):
                launch.reuse(8733, True)
            show.assert_not_called()
            response.status_code = 200
            self.assertTrue(launch.reuse(8733, True))
            show.assert_called_once_with("http://127.0.0.1:8733/")
            self.assertFalse(get.call_args.kwargs["allow_redirects"])

    def test_published_totals_are_consistent_without_private_reports(self):
        data = json.loads(Path("benchmarks/summary.json").read_bytes())
        export_metrics.check_numeric(data)
        natural = data["next_gqa_project_split"]
        retrieval = natural["retrieval"]
        n = retrieval["n"]
        for scope, source in (
            ("known_video", n),
            ("gallery_top1", retrieval["expanded"]["dual_top1"]),
        ):
            report = natural[scope]
            self.assertEqual(report["questions"], n)
            self.assertEqual(report["sources"], retrieval["sources"])
            methods = report["methods"]
            for method, item in methods.items():
                with self.subTest(scope=scope, method=method):
                    self.assertEqual(item["n"], n)
                    self.assertEqual(item["source"], source)
                    self.assertLessEqual(item["coverage"], source)
                    self.assertLessEqual(item["source_answer"], source)
                    for key in ("reader", "expanded", "trained"):
                        self.assertLessEqual(item[key]["cited"], item["coverage"])
                        self.assertLessEqual(item[key]["joint"], item[key]["cited"])
                        self.assertLessEqual(item[key]["joint"], item["source_answer"])
            point = methods["point6"]
            pair = report["point6_trained_minus_reader"]
            self.assertEqual(
                point["trained"]["joint"] - point["reader"]["joint"],
                pair["improved"] - pair["regressed"],
            )

    def test_partial_or_changed_samples_are_rejected_before_indexing(self):
        samples = self.root / "samples"
        samples.mkdir()
        names = {}
        for name in (showcase.FULL, showcase.CUT):
            content = name.encode()
            names[name] = hashlib.sha256(content).hexdigest()
            (samples / name).write_bytes(content)
        receipt = samples / "samples.json"
        receipt.write_text(json.dumps(names))
        self.assertEqual(showcase.sample_ids(samples), names)
        (samples / showcase.FULL).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            showcase.prepare(self.root)
        receipt.write_text(json.dumps({showcase.CUT: names[showcase.CUT]}))
        with self.assertRaises(ValueError):
            showcase.prepare(self.root)
        self.assertFalse(Queue(self.root / "library-home").db.is_file())

    def test_export_rejects_text_flags_and_nonfinite_values(self):
        export_metrics.check_numeric({"paired": [-0.7, 0, 0.1]})
        for value in ("media.mp4", None, False, True, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                export_metrics.check_numeric({"group": [{"value": value}]})

    @unittest.skipUnless(
        Path("data/showcase/samples/samples.json").is_file()
        and all(
            Path("models", s).is_file()
            for s in ("vision.onnx", "tokenizer.json", "text.onnx")
        ),
        "generate showcase samples and install CLIP first",
    )
    def test_concurrent_builds_with_two_real_recordings(self):
        samples = Path("data/showcase/samples")
        expected = showcase.sample_ids(samples)
        (self.root / "videos").mkdir()
        for name in expected:
            shutil.copy2(samples / name, self.root / "videos" / name)
        start = threading.Barrier(2)

        def build():
            start.wait(timeout=10)
            bank = screen_eval.index(self.root)
            return {k: bank.get(k)["attempts"] for k in bank.library()}

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(build) for _ in range(2)]
            for job in jobs:
                self.assertEqual(
                    job.result(timeout=120), dict.fromkeys(expected.values(), 1)
                )

    def test_two_builders_see_a_complete_bank_after_exactly_one_attempt(self):
        videos = self.root / "videos"
        videos.mkdir()
        ids = {hashlib.sha256(x).hexdigest() for x in (b"a", b"b")}
        (videos / "one.mp4").write_bytes(b"a")
        (videos / "two.mp4").write_bytes(b"b")
        start = threading.Barrier(2)

        def build():
            start.wait(timeout=10)
            jobs = screen_eval.index(self.root)
            return {k: jobs.get(k)["attempts"] for k in jobs.library()}

        with (
            patch(
                "videoseek.video.extract", return_value=(np.zeros((3, 2)), 3)
            ) as extract,
            patch("videoseek.video.metadata", return_value={}),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            a, b = [pool.submit(build) for _ in range(2)]
            expected = dict.fromkeys(ids, 1)
            self.assertEqual(a.result(timeout=15), expected)
            self.assertEqual(b.result(timeout=15), expected)
            self.assertEqual(extract.call_count, 2)
            (videos / "two.mp4").write_bytes(b"a")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                screen_eval.index(self.root)
            (videos / "two.mp4").unlink()
            with self.assertRaisesRegex(ValueError, "unexpected"):
                screen_eval.index(self.root)
            (videos / "one.mp4").unlink()
            with self.assertRaises(ValueError):
                screen_eval.index(self.root)
