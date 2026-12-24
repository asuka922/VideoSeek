import json
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

from videoseek import app, choices
from videoseek.evidence import Question, StaleSource, create, finish, proof
from videoseek.jobs import Queue
from videoseek.media import Frame
from videoseek.retrieval import Engine
from videoseek.review import Controller, run_sync
from videoseek.tasks import MAX_ACTIVE, Reviews
from videoseek.verification import compatible, is_result

A = "a" * 64
B = "b" * 64


def scope():
    return {
        "query": "界面现在怎么样？",
        "video_id": "library",
        "confirmation": "always",
        "early_stop": False,
        "ocr": False,
    }


class FakeModel:
    def __init__(self, actions=("later", "enough")):
        self.actions = iter(actions)
        self.visual = 0
        self.text = 0

    def ask(self, system, prompt, props, pictures):
        if pictures:
            self.visual += 1
            out = {
                "left": "进入设置",
                "middle": "选择语言",
                "right": "保存配置",
                "need": next(self.actions),
            }
        elif "ref" in props:
            self.text += 1
            out = {
                "first": "进入设置",
                "ref": "E1.1",
                "second": "保存配置",
                "other": "E2.3",
            }
        else:
            self.text += 1
            out = {"tool": "search", "query": "opening a menu"}
        return out, {"prompt_tokens": 50, "completion_tokens": 8}


class ServiceCase(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.jobs = Queue(self.folder)
        self.jobs.setup()
        self.engine = Engine(self.jobs)
        self.hits = []
        for i, key in enumerate([A, B]):
            path = self.folder / (key + ".mp4")
            path.write_bytes(key.encode())
            (self.jobs.lib / (key + ".json")).write_text(
                json.dumps(
                    {
                        "id": key,
                        "file": str(path),
                        "name": path.name,
                        "duration": 30,
                        "changes": [3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0],
                        "change_ratio": 0.3,
                        "samples": 30,
                    }
                )
            )
            np.save(self.jobs.lib / (key + ".npy"), np.ones((15, 512)))
            self.hits.append(
                {
                    "id": key,
                    "name": path.name,
                    "retrieval": 0.2,
                    "span": [8, 16],
                    "file_rank": i + 1,
                    "moment_rank": 1,
                }
            )

        def pool(_, query, key=None):
            hits = [row for row in self.hits if not key or row["id"] == key]
            return {
                "hits": hits,
                "searched": len(hits),
                "ranker": "pool",
                "localizer": "joint-42",
                "ms": 2,
                "cache": "miss",
            }

        self.engine.moments = Mock(side_effect=pool)

        def samples(_, times):
            return [Frame(t, t, np.zeros((32, 60, 3), np.uint8)) for t in times]

        self.read = stack.enter_context(
            patch("videoseek.media.read_at", side_effect=samples)
        )
        self.model = FakeModel()
        self.controller = Controller(self.engine, self.model)
        self.store = Reviews(self.engine, self.controller)
        self.store.setup()

    def paused(self):
        obj = self.store.submit(scope())
        self.store.process(self.store.claim())
        obj = self.store.get(obj["task_id"])
        self.assertEqual(obj["status"], "needs_input")
        self.assertEqual(obj["usage"]["frames"], 0)
        return obj

    def test_missing_source_and_stale_revision(self):
        obj = self.paused()
        key = obj["task_id"]
        with self.assertRaises(ValueError):
            self.store.transition(key, "resume", "e" * 64)
        np.save(self.jobs.lib / (A + ".npy"), np.zeros((18, 512)))
        with self.assertRaises(StaleSource):
            self.store.transition(key, "resume", A)
        (self.folder / (B + ".mp4")).unlink()
        self.assertEqual(self.store.get(key)["outdated"], [A, B])
        with self.assertRaises(StaleSource):
            self.store.transition(key, "resume", B)
        self.assertEqual(self.model.visual, 0)
        self.store.transition(key, "cancel")
        self.assertIsNone(self.store.claim())

    def test_resume_once_across_restart(self):
        first = self.paused()
        key = first["task_id"]
        worker = Reviews(self.engine, self.controller)
        worker.setup()

        def resume(_):
            try:
                worker.transition(key, "resume", B, first["version"])
                return 1
            except ValueError:
                return 0

        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(sum(pool.map(resume, range(4))), 1)
        item = worker.claim()
        self.controller.step(item)
        self.assertTrue(worker.checkpoint(item))
        self.assertFalse(worker.checkpoint({**item, "version": item["version"] - 1}))
        self.assertEqual(self.model.visual, 1)
        worker = Reviews(self.engine, self.controller)
        worker.setup()
        worker.process(worker.claim())
        out = worker.get(key)
        self.assertEqual(out["status"], "answered")
        self.assertEqual(self.engine.moments.call_count, 1)
        self.assertEqual(self.model.visual, 2)
        self.assertEqual({v["video_id"] for v in out["citations"]}, {B})
        self.assertEqual(len(out["facts"]), 2)
        self.assertEqual(out["usage"]["frames"], 6)
        self.assertEqual(out["usage"]["prompt_tokens"], 150)
        self.assertEqual(len(worker.recent()), 1)
        with self.assertRaises(ValueError):
            worker.transition(key, "resume", B)

    def test_cancel_during_call_wins(self):
        job = self.store.submit(scope())
        pending = self.store.claim()
        self.store.transition(job["task_id"], "cancel")
        self.assertFalse(self.store.checkpoint(pending))
        self.assertEqual(self.store.get(job["task_id"])["status"], "cancelled")

    def test_retry_after_timeout_keeps_committed_observation(self):
        key = self.store.submit({**scope(), "video_id": A})["task_id"]
        original = self.model.ask

        def interrupt(*args):
            if self.model.visual == 1:
                raise TimeoutError()
            return original(*args)

        with patch.object(self.model, "ask", side_effect=interrupt):
            self.store.process(self.store.claim())
        fail = self.store.get(key)
        self.assertEqual(fail["error"]["code"], "timeout")
        self.assertEqual(fail["failed_steps"][0]["usage"]["visual_calls"], 1)
        self.assertEqual(fail["reviewed"], 1)
        self.store.transition(key, "retry")
        self.store.process(self.store.claim())
        done = self.store.get(key)
        self.assertEqual(done["attempts"], 2)
        self.assertEqual(done["reviewed"], 2)
        self.assertEqual(done["status"], "answered")
        self.assertEqual(self.engine.moments.call_count, 1)

    def test_idempotency_wait_and_limits(self):
        def submit(_):
            return self.store.submit(scope(), "same")["task_id"]

        with ThreadPoolExecutor(5) as pool:
            self.assertEqual(len(set(pool.map(submit, range(8)))), 1)
        with self.assertRaises(ValueError):
            self.store.submit({**scope(), "query": "other"}, "same")
        for _ in range(MAX_ACTIVE - 1):
            self.store.submit(scope())
        with self.assertRaises(OverflowError):
            self.store.submit(scope())
        self.assertEqual(self.store.counts(), {"queued": MAX_ACTIVE})

    def test_first_observation_changes_second_look(self):
        req = {**scope(), "video_id": A}

        def path(policy, need):
            ans = run_sync(
                self.engine, {**req, "policy": policy}, FakeModel([need, "enough"])
            )
            return [r["frames"] for r in ans["evidence"]]

        early = path("adaptive", "earlier")
        late = path("adaptive", "later")
        static = path("static", "earlier")
        self.assertEqual(early[0], late[0])
        self.assertEqual(early[0], static[0])
        self.assertEqual(static, path("static", "later"))
        self.assertLess(sum(early[1]), sum(late[1]))

    def test_audio_costs_nothing_and_bad_reference_is_refused(self):
        ans = run_sync(
            self.engine, {"video_id": A, "query": "背景音乐是什么？"}, self.model
        )
        self.assertEqual(ans["status"], "abstained")
        self.engine.moments.assert_not_called()
        out = run_sync(self.engine, {**scope(), "video_id": A, "budget": 3}, self.model)
        self.assertEqual(out["usage"]["frames"], 3)
        self.assertEqual(out["status"], "abstained")
        self.assertFalse(out["citations"])

    def test_api_lifecycle_and_validation(self):
        with (
            patch.object(app, "jobs", self.jobs),
            patch.object(app, "engine", self.engine),
            patch("videoseek.tasks.Controller", return_value=self.controller),
            TestClient(app.app) as client,
        ):
            url = "/api/reviews"
            bad = client.post(url, json={**scope(), "budget": 4})
            self.assertEqual(bad.status_code, 422)
            self.assertEqual(
                client.post(url, json={**scope(), "ground_truth": "no"}).status_code,
                422,
            )
            r = client.post(url, json=scope(), headers={"Idempotency-Key": "r1"})
            self.assertEqual(r.status_code, 202)
            key = r.json()["task_id"]
            path = url + "/" + key

            def wait(status):
                deadline = time.monotonic() + 7
                while time.monotonic() < deadline:
                    task = client.get(path).json()
                    if task["status"] == status:
                        return task
                    time.sleep(0.04)
                self.fail(task)

            first = wait("needs_input")
            self.assertEqual(client.get(url).json()[0]["task_id"], key)
            selected = {"video_id": B, "version": first["version"]}
            self.assertEqual(
                client.post(path + "/resume", json=selected).status_code, 202
            )
            self.assertEqual(
                client.post(path + "/resume", json=selected).status_code, 409
            )
            end = wait("answered")
            self.assertEqual(end["video_id"], B)
            self.assertEqual(client.post(path + "/retry").status_code, 409)
            self.assertEqual(
                client.get("/api/metrics").json()["reviews"]["answered"], 1
            )

    def test_adapter_fallback_recorded(self):
        with patch("videoseek.review.Path.is_file", return_value=False):
            # Check just planning to avoid touching the video in this test.
            context = create({"video_id": A, "query": "show a menu", "mode": "visual"})
            with patch.object(self.jobs, "entry", return_value={"id": A}):
                self.controller.step(context)
        self.assertEqual(context["planner"], "hybrid")
        self.assertEqual(context["effective_planner"], "original")
        self.assertEqual(context["fallback"], ["adapter_missing"])


class ProofTests(unittest.TestCase):
    def test_mcp_partial_evidence_is_also_bound(self):
        from workflows.server import Review

        payload = {
            "task_id": "0" * 32,
            "status": "abstained",
            "stage": "finished",
            "version": 4,
            "sources": [{"id": A, "span": [0, 3], "name": "a"}],
            "partial_facts": [{"text": "选项一", "ref": "E1", "at": 1.2}],
            "partial_citations": [
                {"id": "E1", "video_id": A, "span": [0, 3], "frames": [0.2, 1.2, 2.2]}
            ],
        }
        self.assertEqual(Review.model_validate(payload).partial_facts[0].ref, "E1")
        payload["partial_facts"][0]["at"] = 1.1
        with self.assertRaises(ValueError):
            Review.model_validate(payload)
        payload["partial_facts"][0]["at"] = 1.2
        payload["partial_citations"][0]["video_id"] = B
        with self.assertRaises(ValueError):
            Review.model_validate(payload)

    def test_cross_file_out_of_range_and_forged_reference(self):
        def view(key, label):
            return {
                "id": label,
                "video_id": key,
                "revision": "r",
                "frames": [1.0, 2.0, 3.0],
                "span": [0.0, 4.0],
                "ocr": [[{"text": "原文"}], [], []],
            }

        state = {
            "evidence": [view(A, "E1"), view(B, "E2")],
            "choice": None,
            "sources": [{"id": k, "revision": "r", "duration": 4} for k in (A, B)],
            "trace": [],
        }
        fact = {"text": "原文", "ref": "E1", "at": 1.0, "extractive": True}
        self.assertEqual(len(proof(state, [fact])), 1)
        for altered in [
            {"ref": "E7"},
            {"at": 2.5},
            {"text": "不是原文"},
            {"text": "E4"},
        ]:
            with self.assertRaises(ValueError):
                proof(state, [{**fact, **altered}])
        finish(state, [fact, {**fact, "ref": "E2"}])
        self.assertEqual(state["status"], "abstained")
        state["evidence"][0]["frames"][-1] = 8
        with self.assertRaises(ValueError):
            proof(state, [fact])

    def test_conflicting_object_identifiers_and_pending_status(self):
        rows = [{"lines": ["订单管理", f"订单号 {x}"]} for x in (111, 222)]
        self.assertFalse(compatible(rows, "订单管理里确认结果是什么", "状态"))
        for text in (
            "已提交",
            "订单处理中",
            "待提交",
            "尚未完成",
            "申请已受理",
            "是否已完成",
        ):
            self.assertFalse(is_result(text), text)
        for text in ("下载失败", "已取消", "操作完成"):
            self.assertTrue(is_result(text))

    def test_query_schema_and_time_plan(self):
        self.assertEqual(Question(**scope()).planner, "hybrid")
        for budget in (3, 6, 9):
            pts = [
                t
                for i in range(budget // 3)
                for t in choices.time_plan(
                    {"duration": 8}, "uniform", i, budget, [], ""
                )[0]
            ]
            self.assertEqual(len(set(pts)), budget)
            self.assertTrue(all(0 < t < 8 for t in pts))
