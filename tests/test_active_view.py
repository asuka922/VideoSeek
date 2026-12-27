"""Active sensing invariants. All test images and responses are synthetic."""

import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np

from tests import test_open_qa as base
from tools import open_qa_eval as run
from tools import open_qa_score as score
from videoseek import active_view as active
from videoseek import verification


class Reader(base.Reader):
    def __init__(self, readings, support=True):
        super().__init__()
        self.readings = readings
        self.support = support

    def ask(self, system, prompt, props, images):
        if system == active.READ:
            out = self.readings
        elif system in (active.SINGLE, active.PAIR):
            out = {"ref": "A"}
        elif system == verification.CHECK:
            out = {"support": "充分" if self.support else "不足"}
        else:
            return super().ask(system, prompt, props, images)
        self.calls.append((system, prompt, images))
        return dict(out), {"prompt_tokens": 10, "completion_tokens": 3}


class Acquisition(unittest.TestCase):
    def test_full_window_allows_both_directions_and_diversity(self):
        matrix = np.eye(15, dtype=np.float32)
        seen = [4.8, 15, 25.2]
        vector = matrix[7]
        objectives = {}
        for goal in ("static", "earlier", "later", "transition", "nearby", "explore"):
            picks, audit = active.acquire(matrix, vector, 30, seen, goal, 15)
            self.assertEqual(sorted(set(picks)), picks)
            self.assertEqual(len(picks), 3)
            self.assertTrue(
                all(0 < t < 30 and min(abs(t - s) for s in seen) >= 0.16 for t in picks)
            )
            self.assertEqual(audit[-1]["weight"], 0)
            objectives[goal] = audit[0]["t"]
        self.assertLess(objectives["earlier"], 15)
        self.assertGreater(objectives["later"], 15)
        self.assertGreater(len(set(objectives.values())), 2)
        self.assertTrue(all(x["gap"] >= 0 for x in audit))

    def test_tiny_and_repeated_bins_stable(self):
        for seconds in (0.012, 0.7, 2.4, 30, 120.2):
            args = (
                np.ones((1, 2)),
                np.zeros(2),
                seconds,
                [0, 0, seconds / 2],
                "explore",
                None,
            )
            first = active.acquire(*args)
            self.assertEqual(first, active.acquire(*args))
            self.assertEqual(len(set(first[0])), 3)
        for matrix in (np.array([]), np.array([[np.inf, 1]])):
            with self.assertRaises(ValueError):
                active.acquire(matrix, np.zeros(2), 1, [0.1, 0.5, 0.9], "static", None)

    def test_evidence_changes_only_feedback_arm(self):
        state = {
            "request": {"video_id": base.K, "budget": 6, "policy": "static"},
            "evidence": [{"frames": [5, 15, 25], "need": "earlier", "anchor": 15}],
            "choice": base.K,
            "phrase": "bike",
            "trace": [],
        }
        engine = Mock()
        engine.matrix.return_value = np.ones((15, 2))
        src = {"id": base.K, "span": [0, 30], "duration": 30}
        with (
            patch.object(active.choices, "next_look", return_value={"source": src}),
            patch.object(active.features, "encode_text", return_value=[np.ones(2)]),
        ):

            def get(policy, need, anchor):
                state["request"]["policy"] = policy
                state["evidence"][0].update(need=need, anchor=anchor)
                return active.next_look(engine, state)["times"]

            self.assertEqual(get("static", "earlier", 5), get("static", "later", 25))
            self.assertNotEqual(
                get("adaptive", "earlier", 15), get("adaptive", "later", 15)
            )
            self.assertNotEqual(
                get("adaptive", "nearby", 5), get("adaptive", "nearby", 25)
            )
            state["choice"] = "b" * 64
            with self.assertRaises(ValueError):
                get("adaptive", "earlier", 5)

    def test_time_prior_does_not_assume_unstated_boundaries(self):
        self.assertIsNone(active.focus_times("杯子是什么颜色的？", 60))
        self.assertLess(max(active.focus_times("片头在做什么？", 60)), 20)
        self.assertGreater(min(active.focus_times("快结束时呢？", 60)), 40)
        self.assertEqual(active.intent("开始时和最后两人分别在哪里？"), "pair")
        self.assertEqual(active.intent("他离开之前坐在哪？"), "earlier")
        self.assertEqual(active.intent("小孩身前的是什么？"), "open")

    def test_record_filters_and_two_ordered_times(self):
        self.assertTrue(active.valid("有没有打开门？", "门没有打开"))
        self.assertFalse(active.valid("表上读数是多少？", "男子手持圆表。"))
        self.assertFalse(active.valid("背包是什么颜色？", "背包在地板上。"))
        self.assertFalse(active.valid("小孩戴什么帽子？", "小孩戴什么帽子？"))
        self.assertFalse(active.valid("桌上有什么？", "无据"))
        r = {"video": "x", "caption": "弯腰", "at": 1}
        self.assertEqual(active.options([r, dict(r, at=2, caption="弯腰。")], True), [])
        self.assertEqual(active.options([r, dict(r, caption="站起")], True), [])
        self.assertEqual(
            active.options([r, dict(r, caption="站起", at=2, video="y")], True), []
        )
        self.assertEqual(
            len(active.options([dict(r, at=2, caption="站起"), r], True)), 1
        )


class EndToEnd(unittest.TestCase):
    def setUp(self):
        base.Protocol.setUp(self)
        self.engine.matrix.return_value = np.eye(15, dtype=np.float32)
        self.features = patch.object(
            active.features, "encode_text", return_value=[np.eye(15)[6]]
        )
        self.features.start()
        self.addCleanup(self.features.stop)

    def compare(self, texts, row=base.ROW, support=True):
        model = Reader(texts, support)
        output = run.run_question(self.engine, model, row, active=True)
        self.assertEqual(tuple(p["method"] for p, _, _ in output), run.ACTIVE_METHODS)
        self.assertEqual(
            len(model.calls),
            sum(
                c["incremental"]["visual_calls"] + c["incremental"]["text_calls"]
                for _, _, c in output
            ),
        )
        for pred, _, cost in output:
            self.assertLessEqual(cost["logical"]["frames"], 6)
            self.assertLessEqual(cost["logical"]["visual_calls"], 2)
            self.assertLessEqual(cost["logical"]["text_calls"], 7)
        return {p["method"]: (p, s, c) for p, s, c in output}

    def test_branch_isolation_shared_planner_and_observation(self):
        out = self.compare(dict.fromkeys(verification.SLOTS, "小孩在玩积木"))
        self.engine.moments.assert_called_once()
        g, k = out["G"][1], out["K"][1]
        self.assertEqual(g["pre_hash"], out["A"][1]["pre_hash"])
        self.assertTrue(score.action_pair(g, k)["valid_pair"])
        self.assertEqual(g["state"]["evidence"][0]["need"], "nearby")
        self.assertEqual(g["state"]["evidence"][0], k["state"]["evidence"][0])
        generated = out["K"][2]["incremental"]["visual_calls"]
        self.assertEqual(generated, int(g["decoded"][1] != k["decoded"][1]))
        for step in (g, k):
            visual = [x["input"] for x in step["calls"] if x["visual"]]
            self.assertEqual(
                [x["system"] for x in visual], [active.READ, verification.BLIND]
            )
            self.assertIn(base.ROW["query"], visual[0]["prompt"])
            self.assertNotIn(base.ROW["query"], visual[1]["prompt"])
            self.assertNotIn(base.K, str(visual))
            self.assertNotIn("never-prompt-this-name", str(visual))
        g["state"]["evidence"][0]["need"] = "broken"
        self.assertNotEqual(g["state"]["evidence"][0], k["state"]["evidence"][0])

    def test_single_supported_slot_stops_without_voting(self):
        texts = {"left": "无据", "middle": "小孩在玩积木", "right": "无据"}
        out = self.compare(texts)
        for key in ("G", "K"):
            p, s, c = out[key]
            self.assertEqual(p["status"], "answered")
            self.assertEqual(p["facts"][0]["pts"], s["decoded"][0][1]["pts"])
            self.assertEqual(c["logical"]["frames"], 3)
        self.assertEqual(out["K"][2]["incremental"]["visual_calls"], 0)
        self.assertFalse(score.action_pair(out["G"][1], out["K"][1])["entered_second"])
        blocked = self.compare(texts, support=False)
        self.assertEqual(blocked["G"][0]["status"], "abstained")
        self.assertEqual(blocked["G"][2]["logical"]["frames"], 6)

    def test_order_and_truncation(self):
        row = {**base.ROW, "query": "小孩在开头和结尾分别在干什么？"}
        out = self.compare(
            {"left": "小孩在玩积木", "middle": "无据", "right": "小孩在看书"}, row
        )
        facts = out["G"][0]["facts"]
        self.assertEqual(len(facts), 2)
        self.assertLess(facts[0]["pts"], facts[1]["pts"])
        out = self.compare({"_truncated": True})
        for key in ("G", "K"):
            self.assertEqual(out[key][0]["status"], "failed")
            self.assertEqual(out[key][0]["error"], "truncated model output")
        self.assertEqual(out["A"][0]["status"], "answered")

    def test_identical_follow_up_shares_calls_without_hiding_logical_cost(self):
        with patch.object(active, "acquire", return_value=([2.0, 8.0, 12.0], [])):
            out = self.compare(dict.fromkeys(verification.SLOTS, "小孩在玩积木"))
        p, g, _ = out["G"]
        q, k, c = out["K"]
        self.assertEqual(p["facts"], q["facts"])
        self.assertEqual(c["incremental"]["visual_calls"], 0)
        self.assertEqual(c["incremental"]["text_calls"], 0)
        self.assertEqual(c["incremental"]["prompt_tokens"], 0)
        self.assertEqual(c["logical"]["visual_calls"], 2)
        self.assertEqual(c["incremental"]["frames"], 3)
        self.assertEqual(len(c["paired_replays"]), 2)
        self.assertFalse(score.action_pair(g, k)["same_input_drift"])

    def test_changed_image_and_schema_order_are_not_replayed(self):
        model = base.Reader()
        src = run.source_for(self.engine, base.K)

        def trial():
            return run.Trial(self.engine, model, base.ROW, src)

        first = trial()
        schema = {"left": active.TEXT, "right": active.TEXT}
        first.ask(verification.BLIND, "q", schema, [("a", "image")])
        for fields, data in (
            (dict(reversed(list(schema.items()))), "image"),
            (schema, "other"),
        ):
            second = trial()
            second.twin_calls = first.calls
            second.ask(verification.BLIND, "q", fields, [("a", data)])
            self.assertNotIn("replay", second.calls[0])

    def test_repeated_captions_only_choose_among_bound_rows(self):
        state = {
            "choice": base.K,
            "question": "手上拿着什么？",
            "phrase": "toy",
            "trace": [],
        }
        rows = [
            ({"id": str(i), "caption": "手上拿着积木", "at": t},)
            for i, t in enumerate((2.0, 12.1, 24.0))
        ]
        self.assertEqual(active.representatives(state, rows, self.engine), [rows[1]])
        state["question"] = "开头拿着什么？"
        self.assertEqual(active.representatives(state, rows, self.engine), [rows[0]])
        state["question"] = "结尾手上拿着什么？"
        self.assertEqual(active.representatives(state, rows, self.engine), [rows[2]])

    def test_six_method_diagnostics_and_drift(self):
        out = self.compare(dict.fromkeys(verification.SLOTS, "无据"))
        meta = {"qids": ["q1"], "methods": list(run.ACTIVE_METHODS)}
        p, s, c = ({("q1", key): row[i] for key, row in out.items()} for i in range(3))
        d = score.diagnostics(meta, p, s, c)
        self.assertEqual(d["active_counts"]["valid_pair"], 1)
        s["q1", "G"]["pre_hash"] = "drift"
        with self.assertRaises(ValueError):
            score.diagnostics(meta, p, s, c)

    def test_directed_scoring_complete_roster(self):
        case = base.Scoring()
        case.setUp()
        case.manifest["methods"] = list(run.ACTIVE_METHODS)
        old = {
            (r["qid"], r["method"]): mark
            for r, mark in zip(
                score.mapping(case.qids, 2026), case.ratings, strict=True
            )
        }
        marks = []
        for r in score.mapping(case.qids, 2026, run.ACTIVE_METHODS):
            key = r["qid"], r["method"]
            source = r["qid"], {"G": "A", "K": "B"}.get(key[1], key[1])
            marks.append({**old[source], "id": r["id"]})
            for table in (case.pred, case.costs):
                table[key] = deepcopy(table[source])
        case.ratings = marks
        d = case.score()
        self.assertEqual(d["methods"]["G"], d["methods"]["A"])
        self.assertEqual(d["active_pairs"]["K"]["summary"]["only_G"], 1)
        case.ratings.pop()
        with self.assertRaises(ValueError):
            case.score()
