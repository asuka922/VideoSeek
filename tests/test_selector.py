import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from localization.folds import fold
from localization.freeze import choose
from localization.selector import (
    BASE_DIM,
    FORMAT,
    SLOTS,
    STEP_DIM,
    STEPS,
    MomentRanker,
    describe,
    dual_index,
    fused_scores,
    objective,
    pack,
    rank,
    restore,
    with_prior,
)
from localization.selector_train import policies
from videoseek.features import unit
from videoseek.jobs import Queue
from videoseek.retrieval import Engine
from videoseek.video import localizer, search


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(148)
        self.q = self.matrix(1)[0]
        self.centroid = self.matrix(5).mean(0)

    def matrix(self, n):
        return unit(self.rng.normal(size=(n, 512)))

    def test_source_folds_preserve_crops_and_underscores(self):
        self.assertEqual(
            fold({"vid": "id_with_underscore_0_150"}),
            fold({"vid": "id_with_underscore_180_330"}),
        )

    def test_dual_index_batch_equals_serving(self):
        from localization.mine import retrieve

        bank = {str(i): self.matrix(n) for i, n in enumerate([1, 4, 7, 76, 10, 39])}
        index = dual_index(bank)
        scores = fused_scores(index, self.q, self.centroid)
        idx, sim, _ = retrieve(index, self.q[None], self.centroid[None], np.array([0]))
        np.testing.assert_array_equal(idx[0], np.argsort(-scores))
        np.testing.assert_allclose(sim[0], scores[idx[0]], atol=1e-6)

    def test_one_short_clip_and_padding(self):
        x = self.matrix(1)
        obj = search(x, "", None, 0.0, 0.18, text=self.q)
        self.assertEqual(obj["spans"][0][:2], [0, 0.18])
        rows = describe(x, self.q, self.centroid, 0.0, obj["spans"], obj["relevance"])
        static, seq, inter, valid = pack(rows)
        self.assertEqual(static.shape, (SLOTS, BASE_DIM))
        self.assertEqual(seq.shape, (SLOTS, STEPS, STEP_DIM))
        self.assertEqual(inter.shape, (SLOTS, STEPS, 512))
        self.assertEqual(inter.dtype, np.float16)
        self.assertEqual(valid.sum(), 1)
        for kind in ("linear", "pool", "temporal"):
            m = MomentRanker(kind).eval()
            a, b = rank(m, rows)
            self.assertEqual(len(a), 1)
            self.assertTrue(0 < b < 1)
            self.assertTrue(np.isfinite(a).all())

    def test_multi_positive_and_ignored_slot(self):
        logits = torch.tensor([[0.0, 0.0, 0.0, 1e4]], requires_grad=True)
        valid = torch.tensor([[True, True, True, False]])
        y = torch.tensor([[0.5, 0.8, 0.499, 1.0]])
        loss = objective(logits, torch.tensor([0.0]), y, valid)
        self.assertAlmostEqual(
            float(loss.detach()), np.log(1.5) + 0.2 * np.log(2), places=6
        )
        loss.backward()
        self.assertLess(logits.grad[0, 1], 0)
        self.assertGreater(logits.grad[0, 2], 0)
        self.assertEqual(logits.grad[0, 3], 0)

    def test_empty_pool_supervises_only_coverage(self):
        logits = torch.tensor([[1.0, 2.0], [1.0, 2.0]], requires_grad=True)
        c = torch.zeros(2, requires_grad=True)
        valid = torch.ones_like(logits, dtype=torch.bool)
        loss = objective(logits, c, torch.tensor([[0.0, 0.1], [0.5, 0.1]]), valid)
        loss.backward()
        self.assertEqual(logits.grad[0].abs().sum(), 0)
        self.assertGreater(c.grad[0], 0)
        self.assertLess(c.grad[1], 0)
        lone = objective(logits, c, torch.zeros_like(logits), valid)
        self.assertTrue(torch.isfinite(lone))

    def test_controls_do_not_peek_at_overlaps(self):
        x = torch.zeros(2, 6, BASE_DIM)
        x[:, ::2, 20] = 1
        v = torch.ones((2, 6), dtype=torch.bool)
        chosen = policies((x, None, None, v, None))
        np.testing.assert_array_equal(chosen["same"][0, :2], [0, 1])
        np.testing.assert_array_equal(chosen["switch"][0, :2], [0, 2])

    def test_simple_selection_with_first_hit_gate(self):
        grid = [
            {"kind": k, "alpha": 0, "one": a, "two": b}
            for k, a, b in [
                ("linear", 88, 191),
                ("pool", 93, 191),
                ("temporal", 95, 194),
            ]
        ]
        self.assertEqual(choose(grid, {"1": 90, "2": 175})["kind"], "pool")
        with self.assertRaises(ValueError):
            choose(grid, {"1": 105, "2": 175})

    def test_model_round_trip_with_prior_and_permutation(self):
        x = self.matrix(11)
        rows = describe(
            x, self.q, self.centroid, 0.2, [[0, 8, 0.1], [4, 21, 0.3]], [0.5] * 11
        )
        rows.extend(
            describe(
                self.matrix(2), self.q, self.centroid, 0.15, [[0, 4, 0.5]], [0.5, 0.4]
            )
        )
        inputs = tuple(torch.from_numpy(v[None]) for v in pack(rows))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "net.pt"
            net = MomentRanker("pool").eval()
            net.calibrate(inputs[0], inputs[1], inputs[3])
            with torch.inference_mode():
                a = with_prior(net(*inputs)[0], inputs[0], 0.5)[0, :3]
                b = net(inputs[0], inputs[1].flip(2), inputs[2].flip(2), inputs[3])[0]
                torch.testing.assert_close(net(*inputs)[0], b)
            torch.save(
                {
                    "format": FORMAT,
                    "kind": "pool",
                    "weights": net.state_dict(),
                    "centroid": torch.from_numpy(self.centroid),
                    "prior": 0.5,
                },
                path,
            )
            restored, _ = restore(path)
            np.testing.assert_allclose(rank(restored, rows)[0], a.numpy(), atol=1e-5)

    def test_fallback_no_report_or_trained_models(self):
        with tempfile.TemporaryDirectory() as temp:
            jobs = Queue(Path(temp))
            jobs.setup()
            engine = Engine(jobs)
            for i in (1, 2):
                key = str(i) * 64
                path = jobs.root / f"{i}.mp4"
                path.touch()
                np.save(jobs.lib / (key + ".npy"), self.matrix(10))
                (jobs.lib / (key + ".json")).write_text(
                    json.dumps(
                        {
                            "file": str(path),
                            "id": key,
                            "name": path.name,
                            "duration": 20,
                        }
                    )
                )
            with (
                patch("videoseek.video.LOCALIZER", jobs.root / "absent.pt"),
                patch("videoseek.moments.encode_text", return_value=self.q[None]),
            ):
                self.assertEqual(localizer()[0], None)
                r = engine.moments("local", "tea")
                self.assertEqual(r["ranker"], "distinct_sources")
                self.assertEqual(r["localizer"], "adaptive")
                self.assertNotEqual(r["hits"][0]["id"], r["hits"][1]["id"])
                self.assertEqual(engine.moments("local", "tea")["cache"], "hit")
                known = engine.moments("local", "tea", key)
                self.assertEqual({v["id"] for v in known["hits"]}, {key})
                with self.assertRaises(KeyError):
                    engine.moments("local", "tea", "a" * 64)
                with self.assertRaises(ValueError):
                    engine.moments("benchmark", "tea", key)
