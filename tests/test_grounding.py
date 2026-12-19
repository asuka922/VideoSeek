import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from sft.protocol import action
from tests.test_agent import Script
from tools.check_evidence import choose, lines, paired_delta, planner_query
from videoseek.catalog import Catalog
from videoseek.rerank import shortlist
from videoseek.video_agent import ask_video


class LibraryQuestions(unittest.TestCase):
    def setUp(self):
        self.eng = Mock()
        self.eng.jobs.entry.side_effect = lambda key: {
            "name": key + ".mp4",
            "file": key,
            "duration": 40,
        }
        self.eng.many.return_value = {
            "searched": 12,
            "cache": "miss",
            "ms": 2,
            "hits": [{"id": "a", "span": [0, 10]}, {"id": "b", "span": [0, 10]}],
        }
        self.eng.one.return_value = {
            "cache": "miss",
            "ms": 1,
            "spans": [[4, 8, 3], [12, 18, 1], [30, 40, 0]],
        }
        planner = patch(
            "videoseek.video_agent.plan_action",
            return_value=action("search", query="a man"),
        )
        self.plan = planner.start()
        self.addCleanup(planner.stop)
        frames = patch(
            "videoseek.video_agent.strip_image", return_value=("test", [1, 2, 3])
        )
        self.frames = frames.start()
        self.addCleanup(frames.stop)

    def test_same_span_different_source(self):
        model = Script(
            [
                {"decision": "next", "answer": ""},
                {"decision": "E2", "answer": "有人走路"},
            ]
        )
        r = ask_video(self.eng, "library", "a man", model, "hybrid")
        self.assertEqual(r["video_id"], "b")
        self.assertEqual(r["citation"]["video_name"], "b.mp4")
        self.assertEqual([c.args[0] for c in self.frames.call_args_list], ["a", "b"])
        self.eng.many.assert_called_once_with("local", "a man", 3)
        self.eng.one.assert_not_called()

    @patch("videoseek.video_agent.budget", return_value=1)
    def test_single_hybrid_no_redundant_generation(self, _):
        model = Script([{"decision": "E1", "answer": "有人走路"}])
        r = ask_video(self.eng, "a", "a man", model, "hybrid")
        self.plan.assert_called_once()
        self.assertEqual(r["citation"]["span"], [4, 8])
        self.assertEqual(
            next(s for s in r["trace"] if s["tool"] == "bind")["ids"][0], "4-8"
        )

    def test_library_overview_does_not_pick_arbitrary_source(self):
        self.plan.return_value = action("overview")
        r = ask_video(self.eng, "library", "overview", Script([]), "hybrid")
        self.assertEqual(r["status"], "abstained")
        self.eng.many.assert_not_called()
        self.frames.assert_not_called()

    def test_forged_citation_blocked(self):
        r = ask_video(
            self.eng,
            "library",
            "a man",
            Script([{"decision": "E2", "answer": "假设"}]),
            "hybrid",
        )
        self.assertIsNone(r["citation"])


class EvidenceMetrics(unittest.TestCase):
    def test_contract(self):
        self.assertIsNone(planner_query("not a JSON object"))
        self.assertIsNone(planner_query(json.dumps(action("overview"))))
        self.assertEqual(
            planner_query(json.dumps(action("search", query="cat"))), "cat"
        )

    def test_tied_score_budget(self):
        self.assertEqual(choose([5.0, 4.0, 4.0, 1.0], [21, 16, 7, 8], 2), {2, 3})
        self.assertEqual(
            paired_delta([1, 0], [0, 1], ["v", "v"])["cluster_ci95_pp"], [0.0, 0.0]
        )

    @unittest.skipUnless(
        Path("results/evidence/catalog.jsonl").is_file(),
        "run localization.catalog_train first",
    )
    def test_catalog_recall_and_joint_metrics(self):
        rows = lines("results/evidence/catalog.jsonl")
        report = json.loads(open_report("catalog"))
        self.assertEqual(len(rows), 1550)
        self.assertEqual(len({r["target"] for r in rows}), 1519)
        for row in rows:
            self.assertEqual(row["before"] == 0, row["after"] == 0)
            self.assertEqual(row["after"] == 1, row["top1_after"] == row["target"])
        for k in (1, 3, 5, 10):
            for mode in ("before", "after"):
                hits = sum(0 < r[mode] <= k and r["iou"] >= 0.5 for r in rows)
                self.assertEqual(hits, report["metrics"][f"joint@{k}"][mode]["hits"])

    @unittest.skipUnless(
        Path("results/evidence/budget.jsonl").is_file(),
        "run tools.check_evidence first",
    )
    def test_budget_control(self):
        rows = lines("results/evidence/budget.jsonl")
        summary = json.loads(open_report("budget"))
        for k in ("mlp", "expand_s1", "expand_margin"):
            self.assertEqual(sum(3 if r[k] else 1 for r in rows), summary["windows"])

    def test_ranker_can_reorder_top_ten(self):
        items = {
            "peak": np.array([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5),
            "steady": np.array([[0.8, 0.6]] * 10),
        }
        cat = Catalog.build(items)
        coef = np.zeros(10)
        coef[-1] = 1.0
        with (
            patch("videoseek.rerank.WEIGHTS", Path(__file__)),
            patch(
                "videoseek.rerank.weights",
                return_value=(coef, np.zeros(10), np.ones(10)),
            ),
        ):
            result = shortlist(cat, np.array([1.0, 0.0]), items.get, 1)
        self.assertEqual(result[0][0][0], "steady")


def open_report(name):
    return (Path("results/evidence") / f"{name}.json").read_bytes()
