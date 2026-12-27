"""Synthetic fixtures exercise protocol invariants, never semantic video quality."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tools import open_qa_eval as run
from tools import open_qa_score as grade
from videoseek import evidence, media, review, review_api, tasks, verification
from videoseek.jobs import Queue

K = "a" * 64
ROW = {"qid": "q1", "video_id": K, "query": "小孩在做什么？"}
ANSWER = {"first": "孩子在玩积木", "ref": "1", "second": "", "other": "none"}
REFUSAL = {"first": "", "ref": "none", "second": "", "other": "none"}


class Reader:
    def __init__(self, need="later", direct=None):
        self.need = need
        self.direct = direct if direct is not None else ANSWER
        self.calls = []

    def ask(self, system, prompt, props, images):
        self.calls.append((system, prompt, images))
        response = {
            verification.BLIND: {k: "小孩在玩积木" for k in verification.SLOTS},
            verification.GAP: {"need": self.need},
            verification.SELECT: {"ref": "A", "other": "none"},
            verification.CHECK: {"support": "充分"},
            run.DIRECT: self.direct,
            run.BOUND: self.direct,
            review.PLAN: {"tool": "search", "query": "child with blocks"},
        }[system]
        return response, {"prompt_tokens": 10, "completion_tokens": 3}


def decode(path, times):
    return [
        media.Frame(t, float(int(t)), np.full((12, 15, 3), int(t), np.uint8))
        for t in times
    ]


class Protocol(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        movie = self.folder / "fixture.mp4"
        movie.write_bytes(b"non-video-test")
        self.src = {
            "id": K,
            "name": "never-prompt-this-name.mp4",
            "file": str(movie),
            "duration": 30.0,
            "index_version": "test",
        }
        engine = self.engine = Mock()
        engine.version.return_value = 1
        engine.jobs.entry.return_value = self.src
        self.hits = [
            {"id": K, "span": s, "retrieval": 0.9} for s in ([4.0, 10.0], [17.0, 24.0])
        ]
        engine.moments.return_value = {
            "hits": self.hits,
            "localizer": "joint-42",
            "ranker": "pool",
            "cache": "miss",
            "searched": 1,
            "ms": 1.0,
        }
        stack.enter_context(patch.object(media, "read_at", decode))
        self.path = stack.enter_context(patch.object(review, "Path"))
        self.path.return_value.is_file.return_value = False

    def compare(self, need="later", direct=None):
        self.model = Reader(need, direct)
        return {
            p["method"]: (p, s, c)
            for p, s, c in run.run_question(self.engine, self.model, ROW)
        }

    def test_same_review_contract_and_real_controller(self):
        app = FastAPI()
        app.include_router(review_api.routes)
        jobs = Queue(self.folder)
        jobs.setup()
        jobs.entry = self.engine.jobs.entry
        self.engine.jobs = jobs
        tasks_worker = tasks.Reviews(self.engine)
        tasks_worker.setup()
        app.state.reviews = tasks_worker
        self.assertIs(type(tasks_worker.controller), review.Controller)
        tasks_worker.controller.model = Reader()
        with TestClient(app) as client:
            response = client.post(
                "/api/reviews", json={"video_id": K, "query": ROW["query"]}
            )
            self.assertEqual(response.status_code, 202)
            data = response.json()
            self.assertEqual(data["request"], run.request(ROW).model_dump())
            tasks_worker.process(tasks_worker.claim())
            finished = tasks_worker.get(data["task_id"])
        a = self.compare()["A"]
        self.assertEqual(finished["facts"], a[1]["state"]["facts"])
        self.assertEqual(finished["status"], "answered")
        self.assertEqual(finished["evidence"], a[1]["state"]["evidence"])

    def test_one_prefix_real_location_change_and_cost(self):
        out = self.compare()
        for p, s, c in out.values():
            self.assertEqual(p["status"], "answered", p)
            self.assertEqual(c["logical"]["frames"], 6)
            self.assertEqual(p["video_id"], K)
        a, f = out["A"], out["F"]
        self.assertEqual(a[1]["first_hash"], f[1]["first_hash"])
        self.assertEqual(a[1]["state"]["evidence"][1]["window"], [10.0, 16.0])
        self.assertEqual(f[1]["state"]["evidence"][1]["window"], [17.0, 24.0])
        self.assertTrue(grade.action_pair(a[1], f[1])["pts_set_changed"])
        self.assertEqual(f[2]["incremental"]["visual_calls"], 1)
        self.assertEqual(f[2]["logical"]["visual_calls"], 2)
        self.assertEqual(f[1]["state"]["request"]["policy"], "adaptive")
        self.assertEqual(out["Bplus"][2]["incremental"]["text_calls"], 0)
        self.assertEqual(out["Bplus"][2]["logical"]["text_calls"], 1)
        self.engine.moments.assert_called_once_with("local", "child with blocks", K)
        a[1]["state"]["evidence"][0]["observations"][0] = "mutated"
        self.assertNotEqual(f[1]["state"]["evidence"][0]["observations"][0], "mutated")
        self.assertEqual(
            len(self.model.calls),
            sum(
                c["incremental"]["visual_calls"] + c["incremental"]["text_calls"]
                for _, _, c in out.values()
            ),
        )

    def test_static_ignores_gap_action_name_may_change_without_frame_change(self):
        snapshots = []
        for need in ("later", "earlier", "more", "another"):
            out = self.compare(need)
            a, f = out["A"][1], out["F"][1]
            snapshots.append(f["state"]["evidence"][1]["requested"])
            if need == "more":
                diff = grade.action_pair(a, f)
                self.assertTrue(diff["action_changed"])
                self.assertFalse(diff["pts_sequence_changed"])
                self.assertFalse(diff["image_set_changed"])
                self.assertFalse(diff["same_input_drift"])
            for info in (a, f):
                self.assertEqual(
                    [x["video_id"] for x in info["state"]["evidence"]], [K, K]
                )
        self.assertTrue(all(x == snapshots[0] for x in snapshots))

    def test_different_requested_times_can_land_on_same_frame(self):
        self.hits[1]["span"] = [10.02, 16.02]
        out = self.compare("later")
        pair = grade.action_pair(out["A"][1], out["F"][1])
        self.assertTrue(pair["request_changed"])
        self.assertFalse(pair["pts_set_changed"])
        self.assertFalse(pair["image_set_changed"])

    def test_collapsed_static_pool_uses_fixed_complement(self):
        self.hits.pop()
        before = self.compare("earlier")["F"][1]["state"]["evidence"][1]
        after = self.compare("later")["F"][1]["state"]["evidence"][1]
        self.assertEqual(before["requested"], after["requested"])
        self.assertEqual(len(before["frames"]), 3)

    def test_truncation_even_on_gap_is_not_a_valid_abstention(self):
        original = Reader.ask

        def truncate(reader, system, *args):
            if system == verification.GAP:
                return {"_truncated": True}, {"completion_tokens": 220}
            return original(reader, system, *args)

        with patch.object(Reader, "ask", truncate):
            out = self.compare()
        self.assertEqual(out["A"][0]["status"], "failed")
        self.assertEqual(out["F"][0]["status"], "failed")
        self.assertEqual(out["Bplus"][0]["status"], "answered")

    def test_early_stop_reuses_complete_branch(self):
        out = self.compare("enough")
        self.assertEqual(out["F"][0]["facts"], out["A"][0]["facts"])
        self.assertEqual(out["F"][2]["shared"]["prefix"], "complete")
        self.assertEqual(out["F"][2]["logical"]["frames"], 3)
        self.assertFalse(any(out["F"][2]["incremental"].values()))
        self.assertEqual(out["Bplus"][2]["logical"]["frames"], 6)
        self.assertTrue(grade.action_pair(out["A"][1], out["F"][1])["early_stop"])

    def test_prelook_uses_only_frozen_pool_and_uniform_fill(self):
        out = self.compare()
        a, plus = out["A"][1], out["Bplus"][1]
        self.assertEqual(plus["pre_hash"], a["pre_hash"])
        self.assertEqual(plus["direct_plan"]["windows"], [[4.0, 10.0], [17.0, 24.0]])
        self.assertEqual(
            out["B"][1]["direct_plan"]["times"], [2.5, 7.5, 12.5, 17.5, 22.5, 27.5]
        )
        self.assertEqual(
            [len(t[2]) for t in self.model.calls if t[0] == run.DIRECT], [2, 2]
        )
        with self.assertRaises(ValueError):
            run.prelook(a["state"], 30.0)
        state = evidence.create(run.request(ROW))
        state["candidates"] = [self.hits[0]] * 2 + [{"id": "b" * 64, "span": [12, 16]}]
        plan = run.prelook(state, 30.0)
        self.assertEqual((len(plan["times"]), plan["fill"]), (6, 3))
        state["overview"] = True
        self.assertEqual(run.prelook(state, 30.0)["times"], run.uniform(30.0))

    def test_no_candidates_locked_and_budget_exhausted(self):
        self.hits.clear()
        out = self.compare()
        self.assertEqual(
            [out[m][0]["status"] for m in run.METHODS],
            ["failed", "answered", "failed", "failed"],
        )
        self.assertEqual(out["F"][2]["logical"]["frames"], 0)
        src = run.source_for(self.engine, K)
        trial = run.Trial(self.engine, Reader(), ROW, src)
        trial.state["ms"] = review.MAX_MS
        trial.step()
        self.assertIn("Timeout", trial.error)
        trial = run.Trial(self.engine, Reader(), ROW, src)
        trial.state["usage"]["frames"] = 6
        trial.state.update(stage="observe", status="running")
        trial.step()
        self.assertFalse(trial.calls)
        self.assertEqual(trial.result("A")[0]["status"], "failed")

    def test_stale_revision_or_switch_fails_closed(self):
        trial = run.Trial(self.engine, Reader(), ROW, run.source_for(self.engine, K))
        self.engine.version.return_value = 2
        trial.step()
        self.assertIn("StaleSource", trial.error)
        self.hits[0]["id"] = "b" * 64
        out = self.compare()
        self.assertEqual(out["A"][0]["status"], "failed")
        self.assertEqual(out["A"][2]["logical"]["frames"], 0)

    def test_actual_pts_and_version_match_even_for_direct_answers(self):
        out = self.compare()
        for p, s, _ in out.values():
            self.assertEqual(
                p["facts"][0]["pts"], float(int(p["facts"][0]["requested"]))
            )
            self.assertNotEqual(p["facts"][0]["pts"], p["facts"][0]["requested"])
            state = deepcopy(s["state"])
            state["evidence"][0]["index_version"] = "bad"
            with self.assertRaises(evidence.StaleSource):
                run.bound_facts(state, run.source_for(self.engine, K), s["decoded"])
            with self.assertRaises(ValueError):
                run.bound_facts(s["state"], run.source_for(self.engine, K), [])

    def test_bound_format_uses_identical_citation_rules(self):
        def direct(record):
            results = run.run_question(
                self.engine, Reader(direct=record), ROW, direct_format="bound"
            )
            return [results[i][0]["status"] for i in (1, 2)]

        for first, second, outcome in (
            ("1|孩子在玩积木", "none", "answered"),
            ("1|拿着玩具", "5|放下玩具", "answered"),
            ("none", "none", "abstained"),
            ("1|拿起", "放下", "failed"),
            ("none", "3|放下", "failed"),
            ("4|拿起", "4|放下", "failed"),
            ("5|拿起", "2|放下", "failed"),
            ("1| ", "none", "failed"),
            ("1|拿起|无绑定文字", "none", "failed"),
            ("7|拿起", "none", "failed"),
        ):
            with self.subTest(first=first, second=second):
                self.assertEqual(
                    direct({"first": first, "second": second}), [outcome] * 2
                )
        self.assertEqual(direct({"_truncated": True}), ["failed"] * 2)

    def test_malformed_refusal_and_explicit_negative(self):
        for response in (
            {"_truncated": True},
            {**ANSWER, "ref": "0"},
            {**ANSWER, "ref": "7"},
            {**ANSWER, "ref": "none"},
            {**ANSWER, "first": " "},
            {**ANSWER, "second": "缺引用"},
            {**REFUSAL, "second": "无前项", "other": "3"},
            {**ANSWER, "second": "重复", "other": "1"},
            {**ANSWER, "ref": "5", "second": "逆序", "other": "1"},
        ):
            for method in ("B", "Bplus"):
                self.assertEqual(
                    self.compare(direct=response)[method][0]["status"], "failed"
                )
        self.assertEqual(self.compare(direct=REFUSAL)["B"][0]["status"], "abstained")
        self.assertEqual(
            self.compare(direct={**ANSWER, "first": "没有戴帽子"})["B"][0]["status"],
            "answered",
        )
        with self.assertRaises(ValueError):
            run.check_order([{"at": 0.25}, {"at": 0.25}])

    def test_answer_and_source_metadata_are_not_prompts(self):
        self.compare()
        for text in ("never-prompt-this-name", K, ROW["qid"]):
            self.assertNotIn(text, str([(s, p) for s, p, _ in self.model.calls]))
        for bad in (
            {"gold": "secret"},
            {"group": "x"},
            {"answer": 1},
            {"video_id": "library"},
        ):
            with self.assertRaises(ValueError):
                run.request({**ROW, **bad})
        path = Path(self.src["file"])
        k = run.sha(path)
        inputs = self.folder / "input.jsonl"
        src = self.folder / "sources.jsonl"
        grade.write_rows(inputs, [{**ROW, "video_id": k}])
        grade.write_rows(src, [{"video_id": k, "file": str(path)}])
        (self.folder / "gold.jsonl").write_bytes(b"malformed and not an input")
        self.assertEqual(run.inputs_and_sources(inputs, src)[1], {k: path})
        path.write_bytes(b"replaced")
        with self.assertRaises(evidence.StaleSource):
            run.inputs_and_sources(inputs, src)

    def test_end_to_end_blind_packet_no_approval_no_score(self):
        out = self.compare()
        run_path = self.folder / "run"
        run_path.mkdir()
        manifest = {
            "methods": list(run.METHODS),
            "questions": [ROW],
            "qids": ["q1"],
            "home": str(self.folder),
            "approved_sha256": None,
        }
        run.write_json(run_path / "manifest.json", manifest)
        for idx, field in enumerate(run.OUTPUTS):
            rows = [data[idx] for data in out.values()] if idx < 3 else []
            if idx == 0:
                # Even if the prediction was lost, F must stay in every table.
                rows = rows[:-1]
            grade.write_rows(run_path / (field + ".jsonl"), rows)
        run.write_json(
            run_path / "run.json",
            {"files": {p.name: run.sha(p) for p in run_path.iterdir()}},
        )
        target = self.folder / "packet"
        with patch.object(
            grade, "sha", lambda p: K if p.suffix == ".mp4" else run.sha(p)
        ):
            grade.blind(run_path, target, 2026)
        cards = run.read_rows(target / "blind/cards.jsonl")
        template = run.read_rows(target / "blind/ratings.template.jsonl")
        self.assertEqual(
            {m["run_sha256"] for m in template}, {run.sha(run_path / "run.json")}
        )
        self.assertEqual(len(cards), 4)
        self.assertFalse(any("method" in c for c in cards))
        self.assertEqual(len(list((target / "blind").glob("*.png"))), 3)
        self.assertIn("无有效输出", [x["response"] for x in cards])
        paired = json.loads((target / "private/A_F.json").read_bytes())
        self.assertIsNone(paired["summary"])
        with self.assertRaisesRegex(ValueError, "unscored"):
            grade.score(
                run_path,
                self.folder / "gold",
                self.folder / "marks",
                self.folder / "scores",
                2026,
            )
        with (run_path / "predictions.jsonl").open("ab") as f:
            f.write(b"\n")
        with self.assertRaises(ValueError):
            grade.load_run(run_path)


class Scoring(unittest.TestCase):
    def setUp(self):
        self.qids = ["p1", "p2", "p3", "p4", "neg"]
        self.manifest = {"qids": self.qids}
        self.gold = []
        self.pred = {}
        self.costs = {}
        self.ratings = []
        for q in self.qids:
            self.gold.append(
                {
                    "qid": q,
                    "approval": "approved",
                    "answerable": q != "neg",
                    "reviewer": "H",
                    "group": q,
                    "subject": "物体",
                    "ordered": False,
                    "reason": "test",
                    "video_id": K,
                    "facts": ["可见"],
                    "intervals": [[0, 1]],
                }
            )
        for ref in grade.mapping(self.qids, 2026):
            q, m = ref["qid"], ref["method"]
            status = "answered"
            if q == "neg" and m != "B":
                status = "failed" if m == "F" else "abstained"
            ok = q == "p1" or (q == "p2" and m == "A") or (q == "p3" and m != "A")
            self.pred[q, m] = {
                "status": status,
                "video_id": K,
                "facts": [{"at": 0.3}] if status == "answered" else [],
            }
            self.costs[q, m] = {"logical": {"ms": 1.0}}
            self.ratings.append(
                {
                    "id": ref["id"],
                    "reviewer": "J",
                    "reason": "test",
                    "disputed": False,
                    "all_correct": ok or q == "p4",
                    "supported": ok,
                    "proper_refusal": status == "abstained",
                    "unsupported_claim": q == "neg" and m == "B",
                }
            )

    def score(self):
        return grade.adjudicate(
            self.manifest, self.pred, self.costs, self.gold, self.ratings, 2026
        )[0]

    def test_score_requires_the_matching_run_and_preserves_audit_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            gold = folder / "labels"
            grade.write_rows(gold, self.gold)
            self.manifest["approved_sha256"] = run.sha(gold)
            run.write_json(folder / "run.json", {"synthetic_fixture": True})
            rows = [
                {**x, "run_sha256": run.sha(folder / "run.json")} for x in self.ratings
            ]
            marks = folder / "marks"
            grade.write_rows(marks, rows)
            rows[0]["run_sha256"] = "0" * 64
            grade.write_rows(folder / "stale", rows)
            with patch.object(
                grade,
                "load_run",
                return_value=(self.manifest, self.pred, {}, self.costs),
            ):
                with self.assertRaisesRegex(ValueError, "belong"):
                    grade.score(
                        folder, gold, folder / "stale", folder / "stale-result", 2026
                    )
                grade.score(folder, gold, marks, folder / "score", 2026)
            summary = json.loads((folder / "score/summary.json").read_bytes())
            self.assertEqual(summary["ratings_sha256"], run.sha(marks))
            self.assertEqual(summary["methods"]["F"]["failed"], 1)

    def test_ratings_cannot_override_blind_mapping(self):
        self.ratings[0]["method"] = "F"
        with self.assertRaisesRegex(ValueError, "anonymous"):
            self.score()

    def test_paired_denominators_and_no_failure_credit(self):
        summary = self.score()
        self.assertEqual(summary["simple"], "Bplus")
        self.assertEqual(summary["methods"]["A"]["success"], 2)
        self.assertEqual(summary["methods"]["B"]["unsupported"], 1)
        self.assertEqual(summary["methods"]["F"]["refused"], 0)
        self.assertEqual(summary["methods"]["F"]["failed"], 1)
        for table in summary["pairs"].values():
            self.assertEqual(table["n"], 4)
            self.assertEqual(
                table["summary"],
                {
                    "both": 1,
                    "only_A": 1,
                    "only_other": 1,
                    "neither": 1,
                    "A_minus_other": 0,
                },
            )
        self.gold[0]["ordered"] = True
        self.assertEqual(self.score()["methods"]["A"]["success"], 1)
        self.assertEqual(self.score()["methods"]["A"]["answerable"], 4)

    def test_no_pending_gold_or_unresolved_or_missing_ratings(self):
        self.gold[0]["approval"] = "pending"
        with self.assertRaises(ValueError):
            self.score()
        self.gold[0]["approval"] = "approved"
        self.ratings[0].update(disputed=True, resolution="")
        with self.assertRaises(ValueError):
            self.score()
        self.ratings.pop(0)
        with self.assertRaises(ValueError):
            self.score()
