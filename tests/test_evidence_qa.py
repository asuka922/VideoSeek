"""Constructed evidence-only tests. No external data, VLM, network or checkpoints."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from localization import point
from localization.point_train import loss, targets
from qa import grounded, next_data, next_infer, next_score, point_runtime
from videoseek.media import Frame


class PointTests(unittest.TestCase):
    def test_overlapping_intervals_and_short_final_bin(self):
        target, occ = targets(3, 5.5, [[0.5, 1.5], [1, 2.5], [5, 5.5]])
        np.testing.assert_allclose(occ, [0.75, 0.25, 1 / 3])
        np.testing.assert_allclose(target, [0.6, 0.2, 0.2])
        with self.assertRaises(ValueError):
            targets(1, 1, [[3, 4]])

    def test_no_padding_or_option_order_leak(self):
        rand = np.random.default_rng(2026)
        m = rand.normal(size=(10, 512)).astype("float32")
        text = rand.normal(size=(6, 512)).astype("float32")
        x = point.signals(m, text, "what comes after?", 20.0)
        y = point.signals(m, text[[0, 5, 3, 2, 4, 1]], "what comes after?", 20.0)
        np.testing.assert_allclose(x, y, atol=1.0e-4)
        self.assertEqual(x.shape, (10, point.N_FEATURES))
        for kind in ("linear", "frame", "temporal"):
            model = point.PointRanker(kind).eval()
            z = torch.from_numpy(x)
            a = model(z[None], torch.ones((1, 10), dtype=torch.bool))
            b = model(
                torch.vstack([z, torch.ones_like(z) * 100])[None],
                (torch.arange(20) < 10)[None],
            )
            self.assertTrue(torch.allclose(a, b[:, :10], atol=1.0e-5))
            self.assertTrue((b[:, 10:] < -1e3).all())
            self.assertEqual(len(point.scores(model, x)), 10)
            t = torch.ones((1, 10)) * 0.1
            value = loss(a, torch.ones_like(a, dtype=torch.bool), t, t)
            self.assertTrue(torch.isfinite(value))
            value.backward()

    def test_choose_only_seen_points_and_new_proposals(self):
        score = np.arange(12)
        first = point.propose(score, 24)
        second = point.propose(score, 24, first)
        self.assertEqual(len(set(first + second)), 6)
        self.assertEqual(point.evidence(score, 24, first), max(first))
        with self.assertRaises(ValueError):
            point.evidence(score, 24, [-1.0])
        short = point_runtime.schedule("point", 0.6, np.array([1.0]), 6)
        self.assertEqual(len(set(short)), 6)
        self.assertTrue(all(0 <= v < 0.6 for v in short))

    def test_first_observation_only_affects_active_policy(self):
        a = {"cite": 25.0, "need": "earlier", "frames": [5.0, 25.0, 45.0]}
        b = {**a, "need": "later"}
        self.assertEqual(
            grounded.follow_up(60, a, "uniform"), grounded.follow_up(60, b, "uniform")
        )
        self.assertNotEqual(
            grounded.follow_up(60, a, "active"), grounded.follow_up(60, b, "active")
        )
        self.assertEqual(grounded.survey(60), a["frames"])

    def test_single_pass_respects_frame_and_call_budget(self):
        def call(system, prompt, schema, images, limit):
            self.assertEqual(len(images), 2)
            self.assertNotIn("gold", prompt)
            self.assertEqual(schema["choice"]["enum"], list("ABCDE"))
            return {"choice": "D", "frame": "6"}, {"visual_calls": 1}

        def read(path, times):
            return [
                Frame(t, t - 0.01, np.zeros((28, 36, 3), dtype=np.uint8)) for t in times
            ]

        with patch("videoseek.media.read_at", side_effect=read):
            reply = point_runtime.read(
                call,
                {"seconds": 12, "file": "unused"},
                np.ones((6, 512), dtype="float32"),
                np.ones((6, 512), dtype="float32"),
                "why?",
                list("abcde"),
                "point",
                6,
            )
        self.assertEqual(reply["cite"], reply["frames"][-1])
        self.assertEqual(reply["sampler"], "clip")
        self.assertEqual(len(reply["frames"]), 6)


class QuizContractTests(unittest.TestCase):
    def test_api_rejects_labels_and_allows_five_options_only_in_grounded_mode(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from videoseek.quiz_api import endpoints

        service = FastAPI()
        service.include_router(endpoints(lambda: None))
        valid = {
            "video_id": "library",
            "query": "which option?",
            "options": list("ABCDE"),
            "budget": 6,
            "policy": "point",
            "attribution": "clip",
        }
        with (
            TestClient(service) as client,
            patch("qa.point_runtime.run", return_value={"cite": 1.1}) as run,
        ):
            self.assertEqual(
                client.post("/api/grounded-quiz", json=valid).json(), {"cite": 1.1}
            )
            run.assert_called_once_with(
                None, "library", "which option?", list("ABCDE"), "point", 6, "clip"
            )
            for invalid in (
                {"gold": "A"},
                {"windows": []},
                {"budget": 9},
                {"options": ["a", " A "]},
                {"options": ["a", "b", "c", "d", "e", "f"]},
                {"attribution": "none"},
            ):
                self.assertEqual(
                    client.post(
                        "/api/grounded-quiz", json={**valid, **invalid}
                    ).status_code,
                    422,
                )
            self.assertEqual(run.call_count, 1)
            self.assertEqual(
                client.post(
                    "/api/quiz", json={**valid, "policy": "always"}
                ).status_code,
                422,
            )

    def test_counterfactual_attribution_cannot_change_the_answer(self):
        from qa.next_evidence import alternatives

        first = {"frames": [0.0, 1.0, 2.0], "choice": "B", "cite": 1.0}
        last = {"frames": [4.0, 5.0, 6.0], "choice": "E", "cite": 4.0}
        features = np.zeros((4, point.N_FEATURES))
        features[0, 3] = 1.0
        outputs = alternatives([first, last], 7.0, features, None)
        self.assertTrue(all(v[-1]["choice"] == "E" for v in outputs.values()))
        self.assertEqual(outputs["expanded"][-1]["reader_cite"], 4.0)
        self.assertIn(outputs["expanded"][-1]["cite"], first["frames"])
        self.assertEqual(last["cite"], 4.0)


class ProtocolTests(unittest.TestCase):
    def test_source_sampling_is_disjoint_and_order_independent(self):
        rows = [
            {"video_id": str(i), "qid": str(j)} for i in range(60) for j in range(5)
        ]
        a = next_data.selected(rows, 20)
        b = next_data.selected(reversed(rows), 20)
        c = next_data.selected(rows, 40, skip=20, per_source=None)
        self.assertEqual(a, b)
        self.assertFalse(a.keys() & c.keys())
        self.assertTrue(all(len(v) == 5 for v in c.values()))

    def test_labels_are_separate_and_cannot_enter_input(self):
        key = {
            "answer": "C",
            "video_id": "123",
            "qid": "9",
            "type": "CW",
            "question": "why?",
            **{f"a{i}": v for i, v in enumerate("ABCDE")},
        }
        row, label = next_data.annotation(key, {"location": {"9": [[0, 1], [2, 3]]}})
        self.assertEqual(label["gold"], "C")
        self.assertEqual(set(row), {"id", "video", "question", "options"})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "videos").mkdir()
            (root / "videos/123.mp4").write_bytes(b"media")

            def manifest(r):
                value = {
                    "sources": next_data.dump_lines(
                        root / "sources.jsonl",
                        [{"video": "123", "silent_hash": next_data.digest(b"media")}],
                    ),
                    "inputs": next_data.dump_lines(root / "inputs.jsonl", [r]),
                }
                (root / "manifest.json").write_text(json.dumps(value))

            manifest(row)
            self.assertEqual(next_infer.load_inputs(root)[1], [row])
            (root / "inputs.jsonl").unlink()
            manifest({**row, "gold": "C"})
            with self.assertRaises(ValueError):
                next_infer.load_inputs(root)

    def test_pre_roll_and_repeated_reference_text_keep_every_item(self):
        row = {
            "video_id": "123",
            "qid": "0",
            "answer": "walking",
            "question": "Which action?",
            "type": "DC",
            **{
                f"a{i}": s
                for i, s in enumerate(["walking", "dance", "run", "walking", "swim"])
            },
        }
        item, label = next_data.annotation(row, {"location": {"0": [[-0.1, 2]]}})
        self.assertEqual(len(item["options"]), 5)
        self.assertEqual(label["equivalent"], ["A", "D"])
        self.assertEqual(label["windows"], [[0, 2]])
        self.assertNotIn("equivalent", item)
        for choice, correct in (("A", True), ("D", True), ("E", False)):
            view = {
                "frames": [0, 1, 2],
                "cite": 0,
                "choice": choice,
                "usage": {"visual_calls": 1},
            }
            self.assertEqual(next_score.measure("123", [view], label)["joint"], correct)
        for bad in ([[-1, 2]], [[2, 1]], [[-0.1, -0.05]], []):
            with self.assertRaises(ValueError):
                next_data.annotation(row, {"location": {"0": bad}})
        with self.assertRaises(ValueError):
            next_data.annotation(
                {**row, "answer": "absent"}, {"location": {"0": [[0, 1]]}}
            )

    def test_citation_must_be_seen_and_in_source(self):
        lbl = {"video": "A", "gold": "C", "windows": [[0.0, 1.0], [3.0, 4.0]]}
        view = {
            "frames": [1.0, 2.0, 3.0],
            "choice": "C",
            "cite": 2.0,
            "usage": {"visual_calls": 1},
        }
        for source, cite, answer, expected in [
            ("A", 3.0, "C", True),
            ("A", 1.0, "C", True),
            ("A", 2.0, "C", False),
            ("B", 1.0, "C", False),
            ("A", 1.0, "A", False),
        ]:
            result = next_score.measure(
                source, [{**view, "choice": answer, "cite": cite}], lbl
            )
            self.assertEqual(result["joint"], expected)
        with self.assertRaises(ValueError):
            next_score.measure("A", [{**view, "cite": 0.999}], lbl)
        with self.assertRaises(ValueError):
            next_score.measure("A", [view] * 3, lbl)
