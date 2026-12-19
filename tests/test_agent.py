import unittest
from unittest.mock import Mock, patch

from localization.review_policy import WEIGHTS, budget
from videoseek.video_agent import ask_video


class Script:
    def __init__(self, actions):
        self.actions = iter(actions)

    def ask(self, *args):
        if "reply" in args[2]:
            return {"reply": self.latest, "supported": "yes"}, {}
        if "left" in args[2]:
            return {"left": "手", "middle": "面包", "right": "面包"}, {}
        value = next(self.actions)
        self.latest = value.get("answer", "")
        return value, {"prompt_tokens": 20, "completion_tokens": 1}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.jobs.entry.return_value = {"duration": 120, "file": "test.mp4"}
        self.engine.one.return_value = {
            "ms": 1,
            "cache": "miss",
            "spans": [[0, 6, 3], [12, 20, 2], [25, 39, 1], [41, 48, 0], [60, 70, -1]],
        }
        self.plan = {"tool": "search", "query": "a person holding bread"}
        self.patch = patch(
            "videoseek.video_agent.strip_image", return_value=("test", [1, 2, 3])
        )
        self.patch.start()
        self.addCleanup(self.patch.stop)
        # Keep controller tests independent of the trained review policy.
        if not WEIGHTS.exists():
            policy = patch("videoseek.video_agent.budget", return_value=1)
            policy.start()
            self.addCleanup(policy.stop)

    def ask(self, *actions):
        return ask_video(
            self.engine, "test", "他手里拿的是什么？", Script([self.plan, *actions])
        )

    def test_audio_stop(self):
        ans = ask_video(self.engine, "test", "视频里的背景音乐是什么？", Script([]))
        self.assertEqual(ans["reviewed"], 0)
        self.assertIsNone(ans["citation"])
        self.engine.one.assert_not_called()

    def test_no_hallucinated_citation(self):
        ans = self.ask({"answer": "一块面包", "decision": "E99"})
        self.assertIsNone(ans["citation"])
        self.assertEqual(ans["status"], "abstained")

    def test_answer_without_model_time(self):
        ans = self.ask({"answer": "在 10:00 出现", "decision": "E1"})
        self.assertIsNone(ans["citation"])

    @patch("videoseek.video_agent.budget", return_value=1)
    def test_observation_changes_action(self, _):
        ans = self.ask(
            {"answer": "未见", "decision": "next"}, {"answer": "面包", "decision": "E2"}
        )
        self.assertEqual(ans["citation"]["span"], [12, 20])
        self.assertEqual(ans["reviewed"], 2)
        self.assertEqual(ans["usage"]["prompt_tokens"], 60)

    def test_duplicate_rewrite_stop(self):
        ans = self.ask(
            {"answer": "未见", "decision": "rewrite"}, {"query": self.plan["query"]}
        )
        self.assertIsNone(ans["citation"])
        self.assertEqual(self.engine.one.call_count, 1)

    @patch("videoseek.video_agent.budget", return_value=3)
    def test_frame_budget(self, _):
        ans = self.ask(*[{"answer": "未见", "decision": "next"}] * 3)
        self.assertEqual(ans["reviewed"], 5)
        self.assertIsNone(ans["citation"])

    @unittest.skipUnless(WEIGHTS.is_file(), "run localization.review_policy first")
    def test_policy(self):
        self.assertIn(budget(self.engine.one.return_value["spans"]), (1, 3))
        self.assertEqual(budget([[0, 2, 0]]), 1)

    def test_planner_truncated(self):
        ans = ask_video(self.engine, "test", "test", Script([{"_truncated": True}]))
        self.assertEqual(ans["status"], "abstained")
        self.engine.one.assert_not_called()

    @patch("videoseek.video_agent.budget", return_value=1)
    def test_first_miss_gets_second_look(self, _):
        ans = self.ask(
            {"answer": "未见", "decision": "abstain"},
            {"step": "next"},
            {"answer": "面包", "decision": "E2"},
        )
        self.assertEqual(ans["citation"]["span"], [12, 20])
        self.assertIn("insufficient", [t["tool"] for t in ans["trace"]])
