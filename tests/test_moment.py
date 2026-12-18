import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from localization.decode import decode, iou, score, suppress
from localization.network import Localizer, objective
from localization.signals import signals
from localization.train import split_rows
from videoseek.features import records
from videoseek.video import search


class TemporalTests(unittest.TestCase):
    def test_iou_multiple(self):
        self.assertEqual(iou([4, 8], [[1, 4], [4, 12]]), 0.5)
        self.assertEqual(score([[4, 8, 2], [4, 12, 1]], [[4, 12]]), [1, 0, 0.5, 1])
        self.assertEqual(iou([1, 4], [[4, 10]]), 0)

    def test_nms(self):
        a = np.array([0, 0, 4])
        b = np.array([3, 4, 5])
        kept = suppress(a, b, np.array([3.0, 2.0, 1.0]))
        self.assertEqual([x[:2] for x in kept], [[0, 6], [8, 10]])

    def test_constant_and_single_frame(self):
        z = signals(np.ones((1, 4), np.float32) / 2, np.ones(4) / 2)
        self.assertTrue(np.isfinite(z).all())
        for method in ("fixed", "adaptive", "joint", "region"):
            self.assertEqual(decode(z, method, 1)[0][:2], [0, 2])

    def test_padding_invariance(self):
        m = Localizer().eval()
        x = torch.randn(1, 20, 14)
        valid = torch.arange(20)[None] < 13
        a = m(x, valid)
        x[:, 13:] = 99
        b = m(x, valid)
        torch.testing.assert_close(a[:, :13], b[:, :13])
        torch.testing.assert_close(
            a[:, :13], m(x[:, :13], valid[:, :13]), atol=2e-5, rtol=1e-5
        )

    def test_rank_all_or_none(self):
        for label in [0.0, 1.0]:
            logits = torch.randn(3, 75, 3, requires_grad=True)
            loss = objective(
                logits,
                torch.full_like(logits, label),
                torch.ones(3, 75, dtype=torch.bool),
                "rank",
            )
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())

    @patch(
        "videoseek.video.encode_text",
        return_value=np.ones((1, 4), dtype=np.float32) / 2,
    )
    def test_overlapping_windows(self, _):
        model = Localizer().eval()
        out = search(np.ones((180, 4), np.float32) / 2, "abc", model, 1.0, 359.5)
        self.assertEqual(len(out["relevance"]), 180)
        self.assertTrue(
            all(0 <= a < b <= 359.5 and b - a <= 150 for a, b, _ in out["spans"])
        )

    @unittest.skipUnless(
        Path("data/train.jsonl").exists(), "download annotations first"
    )
    def test_source_disjoint(self):
        rows = records("train") + records("val")
        parts = split_rows(rows)
        self.assertEqual([len(p) for p in parts], [6550, 668, 1550])
        sources = [{rows[i]["vid"][:11] for i in p} for p in parts]
        self.assertEqual(sum(map(len, sources)), len(set.union(*sources)))

    @unittest.skipUnless(
        Path("results/predictions.jsonl").is_file(), "run localization.evaluate first"
    )
    def test_recompute_all_metrics_from_seconds(self):
        # Independent integer-second set implementation, including the exact IoU threshold.
        report = json.loads(Path("results/report.json").read_text())
        rows = [
            json.loads(s)
            for s in Path("results/predictions.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len({r["qid"] for r in rows}), 1550)
        for key, metrics in report["runs"].items():
            vals = []
            for r in rows:
                gold = [set(range(a, b)) for a, b in r["relevant_windows"]]
                overlap = []
                for a, b, _ in r["predictions"][key]:
                    self.assertTrue(0 <= a < b <= r["duration"])
                    t = set(range(a, b))
                    overlap.append(max(len(t & g) / len(t | g) for g in gold))
                v = overlap[0]
                vals.append([v >= 0.5, v >= 0.7, v, max(overlap) >= 0.5])
            np.testing.assert_allclose(
                np.mean(vals, 0) * 100,
                [metrics[k] for k in ("R1@0.5", "R1@0.7", "mIoU", "R5@0.5")],
                atol=0.00051,
            )


if __name__ == "__main__":
    unittest.main()
