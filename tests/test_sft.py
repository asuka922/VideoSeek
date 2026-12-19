import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from transformers import AutoTokenizer

from sft.evaluate import score
from sft.model import BASE, DATA, RESULT, read
from sft.protocol import (
    action,
    decisions,
    encode,
    expected,
    observation,
    parse,
    prompt_ids,
    validate,
)
from sft.train import samples
from videoseek.video_agent import ask_video


class TrajectoryTests(unittest.TestCase):
    @unittest.skipUnless((DATA / "manifest.json").is_file(), "run sft.build first")
    def test_no_split_overlap_or_label_fields_in_messages(self):
        sources = set()
        prompts = set()
        for split in ["train", "dev", "test"]:
            for row in read(split):
                self.assertNotIn(row["question"].casefold(), prompts)
                prompts.add(row["question"].casefold())
                if "source" in row:
                    self.assertNotIn(row["source"], sources)
                    sources.add(row["source"])
                    self.assertEqual(
                        set(row["observation"]), {"ranked_ids", "review_k"}
                    )
                msgs, call = list(decisions(row))[-1]
                self.assertEqual(
                    row["messages"],
                    msgs + [{"role": "assistant", "content": encode(call)}],
                )

    @unittest.skipUnless(
        (DATA / "manifest.json").is_file()
        and (Path(BASE) / "tokenizer.json").is_file(),
        "run tools.bootstrap and sft.build first",
    )
    def test_masked_inputs(self):
        tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
        turns = [turn for row in read("train") for turn in decisions(row)]
        for (messages, target), (ids, labels) in zip(
            turns, samples(tok, "train"), strict=True
        ):
            boundary = len(prompt_ids(tok, messages))
            self.assertEqual(labels[:boundary], [-100] * boundary)
            self.assertEqual(labels[boundary:], ids[boundary:])
            self.assertEqual(ids[-1], tok.eos_token_id)
            self.assertEqual(tok.decode(ids[boundary:-1]), encode(target))

    @unittest.skipUnless(
        (RESULT / "fewshot.json").is_file() and (DATA / "manifest.json").is_file(),
        "run sft.build, sft.evaluate and sft.fewshot first",
    )
    def test_reports_against_logs(self):
        report = json.loads((RESULT / "report.json").read_bytes())
        report["fewshot"] = json.loads((RESULT / "fewshot.json").read_bytes())[
            "metrics"
        ]
        rows = read("test")
        for k, metrics in report.items():
            logs = [
                json.loads(x) for x in (RESULT / f"{k}.jsonl").read_bytes().splitlines()
            ]
            result, replayed = score(
                rows, [s["raw"] for row in logs for s in row["steps"]]
            )
            self.assertEqual(replayed, logs)
            self.assertEqual(result, metrics)

    def test_validation(self):
        self.assertIsNone(parse('{"name":"search","name":"overview"}'))
        self.assertFalse(validate(action("search", query="  ")))
        self.assertFalse(validate(action("search", query="dog", path="private")))
        self.assertFalse(validate(action("delete")))
        obs = observation([[44, 62], [2, 4], [6, 8]], 1)
        self.assertTrue(validate(expected(obs), obs))
        for ids in [["2-4"], ["44-62", "2-4"], ["999-999"], []]:
            self.assertFalse(validate(action("inspect_frames", ids=ids), obs))

    @patch(
        "videoseek.video_agent.plan_action", return_value=action("search", query="踢球")
    )
    def test_translation_retry(self, planner):
        engine = Mock()
        engine.jobs.entry.return_value = {"file": "dummy"}
        engine.one.return_value = {"spans": []}
        model = Mock()
        model.ask.side_effect = [
            ({"query": "踢球"}, {}),
            ({"query": "playing soccer"}, {}),
        ]
        answer = ask_video(engine, "id", "踢球", model, "sft")
        engine.one.assert_called_once_with("id", "playing soccer")
        self.assertEqual(
            [t["attempt"] for t in answer["trace"] if t["tool"] == "translate"], [1, 2]
        )

    @patch("sft.runtime.assets", return_value=(Mock(), Mock()))
    @patch("sft.model.generate", return_value=["invalid"])
    def test_invalid_call_routes_to_original(self, g, a):
        engine = Mock()
        engine.jobs.entry.return_value = {"file": "dummy"}
        model = Mock()
        model.ask.return_value = ({"tool": "unsupported", "query": ""}, {})
        answer = ask_video(engine, "id", "Who uploaded this?", model, "sft")
        self.assertTrue(answer["trace"][0]["fallback"])
        self.assertEqual(answer["status"], "abstained")
        engine.one.assert_not_called()
