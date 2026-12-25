"""No GPU needed. Test unlabeled paths with stubs and recompute archived metrics."""

import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from qa import risk, runtime
from qa.fit import MODEL, OUT, predict
from qa.prepare import ROOT, components, partition, read, sources
from qa.review import review
from qa.signals import NAMES
from videoseek import quiz_api


def rows(name):
    return list(map(json.loads, (OUT / (name + ".jsonl")).read_bytes().splitlines()))


def summary(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


class TestProtocol(unittest.TestCase):
    def test_transitive_source_groups(self):
        clips = [
            "123456",
            "123456_reverse",
            "123456_654321",
            "654321_888888",
            "888888_reverse",
        ]
        groups = components(clips + ["777777"])
        self.assertEqual(len({groups[k] for k in clips}), 1)
        self.assertNotEqual(groups["777777"], groups["123456"])
        self.assertEqual(len({partition(groups[k]) for k in clips}), 1)
        self.assertEqual(groups, components(reversed([*clips, "777777"])))

    def test_review_rotation_including_logits(self):
        for n in (2, 3, 4):
            opts = list("abcd"[:n])
            for target in range(n):
                raw = {
                    "pick": target,
                    "logits": [-float(abs(i - target)) for i in range(n)],
                }
                with patch("qa.review.predict", return_value=raw) as predict_mock:
                    result = review("img", "when?", opts)
                self.assertEqual(predict_mock.call_args.args[2], opts[1:] + opts[:1])
                self.assertEqual(result["pick"], (target + 1) % n)
                self.assertEqual(result["pick"], int(np.argmax(result["logits"])))

    def test_retrieval_uses_options_symmetrically(self):
        ids = ["first", "second"]
        vec = {
            "q": np.array([1.0, 0.0]),
            "q a": np.array([-0.8, 0.6]),
            "q b": np.array([-0.6, 0.8]),
        }
        matrix = np.repeat(np.eye(2)[:, None, :], 8, axis=1)
        self.assertEqual(
            runtime.rank_bank(ids, matrix, "q", ["a", "b"], vec, False), ids
        )
        for opts in (["a", "b"], ["b", "a"]):
            self.assertEqual(
                runtime.rank_bank(ids, matrix, "q", opts, vec, True), ids[::-1]
            )

    def test_padding_cannot_win(self):
        x = torch.tensor([[[-1.0], [-2.0], [100.0], [200.0]]])
        mask = torch.tensor([[True, True, False, False]])
        self.assertEqual(predict(x, mask, {"coef": [1.0]}).argmax().item(), 0)

    def test_skip_means_no_second_call(self):
        self.assertFalse(any(name.startswith("second") for name in risk.FEATURES))
        with (
            patch("qa.runtime.frame_strip", return_value=("picture", [1, 2, 3])),
            patch("qa.runtime.predict", return_value={"pick": 1}) as initial,
            patch("qa.runtime.inspect", return_value=(None, None, None, "grid")),
            patch("qa.runtime.decide", return_value=(0.01, False)),
            patch("qa.runtime.review") as second,
            patch("qa.runtime.verifier") as verifier,
        ):
            reply = runtime.answer_file("v", "q", ["a", "b"], {}, policy="risk")
        initial.assert_called_once()
        second.assert_not_called()
        verifier.assert_not_called()
        self.assertEqual(
            (reply["base"], reply["selected"], reply["vlm_calls"]), (1, 1, 1)
        )
        self.assertIsNone(reply["dense"])

    def test_review_bound_handles_ties_and_signed_weights(self):
        log, vote = NAMES.index("second_logit"), NAMES.index("second_vote")
        for n in (2, 3, 4):
            for sign in (-1, 1):
                coef = np.zeros(len(NAMES))
                coef[0], coef[log], coef[vote] = 1, sign, -0.6 * sign
                x = np.zeros((n, len(NAMES)))
                x[1, 0] = 3
                self.assertFalse(runtime.review_bound(x, coef)["skip"])
                x[1, 0] += 0.01
                decision = runtime.review_bound(x, coef)
                self.assertTrue(decision["skip"])
                for i in range(n):
                    y = x.copy()
                    y[:, log] = -2.4
                    y[i, log] = 0
                    y[i, vote] = 1
                    y -= y.mean(0)
                    self.assertEqual(int((y @ coef).argmax()), decision["candidate"])

    def test_early_exit_can_correct_the_first_answer(self):
        coef = np.zeros(len(NAMES))
        coef[NAMES.index("clip_avg")] = 1
        coef[NAMES.index("second_vote")] = 1
        features = np.zeros((2, len(NAMES)))
        features[1, NAMES.index("clip_avg")] = 2
        with (
            patch("qa.runtime.frame_strip", return_value=("picture", [1, 2, 3])),
            patch("qa.runtime.predict", return_value={"pick": 0}),
            patch("qa.runtime.inspect", return_value=(None, None, None, "grid")),
            patch("qa.runtime.make", return_value=features),
            patch("qa.runtime.review") as second,
            patch("qa.runtime.verifier", return_value=coef),
        ):
            reply = runtime.answer_file("v", "q", ["a", "b"], {}, policy="bounded")
        second.assert_not_called()
        self.assertEqual(
            (reply["base"], reply["selected"], reply["vlm_calls"]), (0, 1, 1)
        )
        self.assertIsNone(reply["scores"])
        self.assertTrue(reply["review_bound"]["skip"])

    def test_failed_request_releases_slot(self):
        with (
            patch("qa.runtime.encode_phrases", side_effect=ValueError("missing")),
            self.assertRaises(ValueError),
        ):
            runtime.quiz(Mock(), "library", "q", ["a", "b"])
        self.assertTrue(runtime.SLOTS.acquire(blocking=False))
        runtime.SLOTS.release()


class TestQuizRoutes(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(quiz_api.endpoints(lambda: None))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_only_valid_options_and_video_ids_enter_runtime(self):
        good = {
            "video_id": "library",
            "query": "which?",
            "options": ["first", "second"],
        }
        with patch("videoseek.quiz_api.quiz", return_value={"selected": 0}) as run:
            for bad in (
                {"options": ["A", " a "]},
                {"options": [" "]},
                {"video_id": "../a.mp4"},
                {"options": ["<|user|>", "abc"]},
                {"query": "  "},
                {"policy": "wrong"},
            ):
                self.assertEqual(
                    self.client.post("/api/quiz", json=good | bad).status_code, 422
                )
            run.assert_not_called()
            self.assertEqual(
                self.client.post("/api/quiz", json=good | {"policy": "risk"}).json(),
                {"selected": 0},
            )
            run.assert_called_once_with(
                None, "library", "which?", ["first", "second"], "risk"
            )

    def test_retry_excludes_annotations_and_restricts_video(self):
        row = {
            "video": "123456",
            "gold": 1,
            "q": "when?",
            "opts": ["now", "then"],
            "task": "order",
        }
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(quiz_api, "ROOT", Path(folder)),
            patch.object(quiz_api, "results", return_value=({}, {1: row})),
            patch.object(quiz_api, "answer_file", return_value={"selected": 1}) as run,
        ):
            path = Path(folder) / "123456.mp4"
            path.write_bytes(b"abcdefgh")
            url = "/api/qa-eval/1/"
            self.assertEqual(
                self.client.get(
                    url + "video/target", headers={"Range": "bytes=2-5"}
                ).content,
                b"cdef",
            )
            self.assertEqual(self.client.get(url + "video/other").status_code, 422)
            self.assertEqual(
                self.client.post(url + "retry?policy=risk").status_code, 200
            )
            run.assert_called_once_with(path, row["q"], row["opts"], policy="risk")
            self.assertEqual(self.client.post("/api/qa-eval/2/retry").status_code, 404)
            row["video"] = "../invalid"
            self.assertEqual(self.client.get(url + "video/target").status_code, 404)


@unittest.skipUnless(
    (ROOT / "manifest.json").exists() and (OUT / "budget.jsonl").exists(),
    "Local TempCompass data required",
)
class TestArchivedQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts = [read(s) for s in ("train", "dev", "test")]
        cls.replay = rows("replay")

    def test_no_source_or_fold_leakage(self):
        sets = [
            {src for r in part for src in sources(r["video"])} for part in self.parts
        ]
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
        self.assertEqual([len(r) for r in self.parts], [917, 246, 417])
        cross = rows("cross-fit")
        self.assertEqual(
            sorted(r["id"] for r in cross),
            sorted(r["id"] for r in self.parts[0] + self.parts[1]),
        )
        self.assertEqual(
            len({(r["group"], r["fold"]) for r in cross}),
            len({r["group"] for r in cross}),
        )

    def test_checkpoint_selection_and_failures(self):
        m = json.loads(MODEL.read_bytes())
        self.assertEqual(m["features"], NAMES)
        self.assertEqual(
            m["selected"],
            min([m["ce_only"], *m["candidates"]], key=lambda t: t["dev_nll"]),
        )
        self.assertEqual(
            m["manifest_sha256"],
            hashlib.sha256((OUT / "split.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            summary("report")["model_sha256"],
            hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        )
        a = {r["id"]: r["pick"] for r in rows("vlm-train")}
        self.assertEqual(
            sorted(r["id"] for r in rows("failures-train")),
            sorted(r["id"] for r in self.parts[0] if r["gold"] != a[r["id"]]),
        )

    def test_all_transitions_and_linear_explanations(self):
        counts = Counter()
        details = summary("attribution")
        self.assertEqual(
            [r["id"] for r in self.parts[2]], [r["id"] for r in self.replay]
        )
        for r in self.replay:
            old, new = r["base"] == r["gold"], r["selected"] == r["gold"]
            transition = (("miss", "fixed"), ("regressed", "kept"))[old][new]
            self.assertEqual(r["transition"], transition)
            counts[transition] += 1
            detail = details[str(r["id"])]
            self.assertAlmostEqual(
                sum(detail["contributions"].values()), detail["margin"], delta=0.000013
            )
            self.assertGreaterEqual(detail["margin"], -1e-7)
        self.assertEqual(dict(counts), summary("audit")["transitions"])
        self.assertEqual(
            counts["kept"] + counts["fixed"],
            summary("report")["all"]["selected"]["hits"],
        )

    def test_gallery_requires_both_hits(self):
        data = rows("gallery")
        report = summary("gallery")
        self.assertEqual(
            [(r["id"], r["target"], r["gold"]) for r in data],
            [(r["id"], r["video"], r["gold"]) for r in self.parts[2]],
        )
        for route, key in (
            ("before", "original"),
            ("after", "base"),
            ("after", "selected"),
        ):
            self.assertTrue(
                all(
                    (r[route] == r["target"]) == (r["rank_" + route] == 1) for r in data
                )
            )
            self.assertEqual(
                sum(r[route] == r["target"] and r[key] == r["gold"] for r in data),
                report["joint_" + key],
            )
            self.assertEqual(
                sum(r["rank_" + route] <= 5 for r in data),
                report["video_" + route + "_r5"],
            )

    def test_budget_is_matched(self):
        budget = rows("budget")
        report = summary("budget")
        model = json.loads(risk.MODEL.read_bytes())
        self.assertEqual(
            report["risk_model_sha256"],
            hashlib.sha256(risk.MODEL.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            sum(r["review"] for r in budget),
            sum(r["confidence_review"] for r in budget),
        )
        self.assertEqual(
            len(budget) + sum(r["review"] for r in budget),
            report["risk"]["total_vlm_calls"],
        )
        for route, row in zip(budget, self.replay, strict=True):
            self.assertEqual(route["id"], row["id"])
            self.assertEqual(route["review"], route["risk"] >= model["threshold"])
            self.assertEqual(
                route["pick"], row["selected"] if route["review"] else row["base"]
            )


if __name__ == "__main__":
    unittest.main()
