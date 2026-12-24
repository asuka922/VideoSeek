import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from workflows.review import execute
from workflows.server import ReviewUsage, ask_video, start_review

A = "a" * 64
B = "b" * 64


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "state.sqlite"
        self.hit = {"id": A, "name": "one", "span": [2, 5]}
        self.other = {"id": B, "name": "two", "span": [1, 4]}
        self.tool = AsyncMock()
        stub = patch("workflows.review.call", self.tool)
        stub.start()
        self.addCleanup(stub.stop)

    async def run_step(self, action, **kwargs):
        return await execute(None, self.db, "run-1", action, **kwargs)

    async def test_restart_select_only_within_snapshot(self):
        self.tool.side_effect = [
            {"hits": [self.hit, self.other]},
            {"status": "abstained", "citations": []},
        ]
        first = await self.run_step("start", query="cut", question="what?")
        self.assertEqual(first["pending"], ["confirm"])
        with self.assertRaises(ValueError):
            await self.run_step("resume", choice=3)
        restored = await self.run_step("status")
        self.assertEqual(restored["hits"], first["hits"])
        last = await self.run_step("resume", choice=2)
        self.assertEqual(last["status"], "abstained")
        self.assertEqual(last["video_id"], B)
        self.tool.assert_awaited_with(None, "ask_video", video_id=B, question="what?")
        with self.assertRaises(ValueError):
            await self.run_step("resume", choice=1)
        self.assertEqual(self.tool.await_count, 2)

    async def test_cancel_never_calls_vlm(self):
        self.tool.return_value = {"hits": [self.hit]}
        await self.run_step("start", confirm=True, query="cut", question="what?")
        result = await self.run_step("resume", choice=0)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["pending"], [])
        self.assertEqual(self.tool.await_count, 1)

    async def test_only_failed_node_is_retried(self):
        self.tool.side_effect = [
            {"hits": [self.hit]},
            RuntimeError("busy"),
            {"status": "answered"},
        ]
        with self.assertRaisesRegex(RuntimeError, "busy"):
            await self.run_step("start", query="cut", question="what?")
        self.assertEqual((await self.run_step("status"))["pending"], ["answer"])
        self.assertEqual((await self.run_step("retry"))["status"], "answered")
        self.assertEqual(
            [c.args[1] for c in self.tool.await_args_list],
            ["search_videos", "ask_video", "ask_video"],
        )

    async def test_empty_list_stops(self):
        self.tool.return_value = {"hits": []}
        out = await self.run_step("start", query="cut", question="what?")
        self.assertEqual(out["status"], "empty")
        self.assertEqual(self.tool.await_count, 1)

    async def test_text_review_can_be_retried_without_duplicating_the_task(self):
        data = {
            "task_id": "d" * 32,
            "version": 1,
            "status": "queued",
            "stage": "plan",
            "sources": [],
            "usage": {"visual_calls": 0, "text_calls": 0, "frames": 0, "ocr_frames": 0},
        }
        with patch(
            "workflows.server.request", new_callable=AsyncMock, return_value=data
        ) as request:
            result = await start_review(
                "查看表单", screen_reader="ocr", request_key="q-1"
            )
            self.assertEqual(result.usage.ocr_cache_hits, 0)
            self.assertEqual(request.await_args.kwargs["request_key"], "q-1")
            self.assertEqual(request.await_args.args[1]["mode"], "screen")
            self.assertEqual(request.await_args.args[1]["confirmation"], "always")
            with self.assertRaises(ValueError):
                await start_review("查看表单", screen_reader="ocr", mode="visual")
            request.assert_awaited_once()
        with self.assertRaises(ValueError):
            ReviewUsage.model_validate({**data["usage"], "ocr_cache_hits": 1})

    async def test_reject_unbound_answer(self):
        result = {"status": "answered", "answer": "yes", "reviewed": 1, "citations": []}
        with patch(
            "workflows.server.request", new_callable=AsyncMock, return_value=result
        ):
            with self.assertRaises(ValueError):
                await ask_video(A, "what?")
            result["citations"] = [
                {"video_id": B, "span": [10, 15], "frames": [12, 13]}
            ]
            with self.assertRaises(ValueError):
                await ask_video(A, "what?")
            result["citations"][0]["video_id"] = A
            self.assertEqual((await ask_video(A, "what?")).status, "answered")
