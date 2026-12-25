"""Multiple operations can share identical visual layouts and conflicting outcomes."""

import os
import unittest
from unittest.mock import patch

import numpy as np

from tools.chain_audit import bound
from videoseek import choices, controls, screen, verification
from videoseek.evidence import create
from videoseek.media import Frame

KEY = "c" * 64


def words(*texts):
    return [
        {"text": text, "confidence": 0.99, "bbox": [10, 30 * i, 132, 30 * i + 24]}
        for i, text in enumerate(texts)
    ]


def scene(question, lines, *, reader="ocr"):
    state = create({"query": question, "video_id": KEY, "screen_reader": reader})
    state["goal"] = choices.goal(question)
    view = {
        "id": "E1",
        "video_id": KEY,
        "revision": "one",
        "span": [0, 16],
        "frames": [1.0, 7.0, 13.0],
        "requested": [1.0, 7.0, 13.0],
        "ocr": lines,
        "need": "more",
        "reader": reader,
        "observations": ["未核实"] * 3,
    }
    state.update(
        screen=True,
        evidence=[view],
        sources=[{"id": KEY, "revision": "one", "duration": 17}],
    )
    return state, view


def no_model(*args):
    raise AssertionError("text-only mode must never use a generative model")


class ScreenControls(unittest.TestCase):
    def test_explicit_identifier_can_only_bind_unambiguous_rows(self):
        self.assertEqual(controls.ids("单号：Ｑ５６４最终状态？"), {"Q564"})
        self.assertEqual(controls.ids("Order No. 0240"), {"0240"})
        self.assertEqual(controls.ids("编号 03451 和 ID B-404"), {"03451", "B-404"})
        data = [
            {"lines": ["编号", "03451", "操作失败"]},
            {"lines": ["编号 03451", "编号 03452", "处理完成"]},
            {"lines": ["编号 034511", "处理完成"]},
            {"lines": ["处理中"]},
        ]
        self.assertEqual(controls.relevant(data, "编号 03451"), data[:1])
        self.assertEqual(controls.relevant(data, "编号 03451 和编号 03452"), [])
        weak = words("编号 03451", "操作失败")
        weak[0]["confidence"] = 0.70
        self.assertEqual(controls.relevant([{"regions": weak}], "编号 03451"), [])

    def test_refuse_unseen_id_even_if_the_other_two_succeeded(self):
        for prompt in ["编号 83510", "编号 83511 和编号 83512", ""]:
            state, _ = scene(
                prompt + " 最后处理结果是什么？",
                [words("编号 83511", "处理完成"), words("编号 83512", "处理完成"), []],
            )
            verification.verify(state, no_model)
            self.assertEqual(state["status"], "abstained")
            self.assertEqual(state["citations"], [])

    def test_wrong_result_later_cannot_displace_the_matching_frame(self):
        state, view = scene(
            "编号 83102 最终处理结果？",
            [
                words("编号 83101", "操作失败"),
                words("编号 83102", "处理完成"),
                words("编号 83103", "操作失败"),
            ],
        )
        self.assertEqual(verification.guide(state, view), ("enough", 7))
        verification.verify(state, no_model)
        self.assertEqual(state["status"], "answered")
        self.assertEqual(state["facts"][0]["at"], 7)
        self.assertEqual(bound({"object": "83102", "source": KEY}, state), "target")
        self.assertEqual(bound({"object": "83101", "source": KEY}, state), "other_id")

    def test_two_facts_must_come_from_the_requested_object(self):
        for second, expected in [("19341", "answered"), ("19342", "abstained")]:
            state, view = scene(
                "编号 19341 提交前最后选的场地是什么，之后的结果呢？",
                [
                    words("编号 19341", "确认", "场地", "东厅"),
                    words("编号 " + second, "保存成功"),
                    words("编号 19342", "操作失败"),
                ],
            )
            verification.verify(state, no_model)
            self.assertEqual(state["status"], expected)
            if expected == "answered":
                self.assertEqual([f["at"] for f in state["facts"]], [1, 7])
            else:
                self.assertEqual(verification.guide(state, view), ("later", 1))

    def test_progress_does_not_prove_an_outcome_and_can_anchor_search(self):
        state, view = scene(
            "编号 41887 提交前最后选择的场地是什么，之后显示什么结果？",
            [
                words("编号 41886", "已取消"),
                words("编号 41887", "处理中"),
                words("编号 41888", "保存成功"),
            ],
        )
        need, at = verification.guide(state, view)
        self.assertEqual((need, at), ("nearby", 7))
        times, action = choices.time_plan(
            {"duration": 16, "changes": list(range(2, 16, 2))},
            "adaptive",
            1,
            6,
            [{**view, "anchor": at}],
            need,
        )
        self.assertEqual(action, "nearby")
        self.assertTrue(min(times) < at < max(times))
        verification.verify(state, no_model)
        self.assertEqual(state["status"], "abstained")

    def test_status_in_question_requires_actual_result_and_no_conflict(self):
        weak = words("报名成功")
        weak[0]["confidence"] = 0.89
        for lines, expected in [
            ([words("报名成功")], "报名成功"),
            ([words("报名失败")], "报名失败"),
            ([words("正在处理")], None),
            ([words("报名成功", "确认提交")], None),
            ([weak], None),
            ([words("报名成功"), words("报名失败")], None),
            ([words("如何报名成功？")], None),
        ]:
            with self.subTest(lines=lines):
                state, _ = scene("活动报名成功了吗？", lines + [[]] * (3 - len(lines)))
                verification.verify(state, no_model)
                if expected is None:
                    self.assertEqual(state["status"], "abstained")
                else:
                    self.assertEqual([f["text"] for f in state["facts"]], [expected])

    def test_implicit_field_requires_a_unique_confirmed_change(self):
        question = "报名时一开始选的哪场，后来换到了哪场？"
        for other, expected in [
            ("", "answered"),
            ("补考场次", "abstained"),
        ]:
            before, after = words("参加场次", "周一"), words("参加场次", "周三")
            if other:
                for lines, value in [(before, "下午"), (after, "上午")]:
                    for box in words(other, value):
                        box["bbox"][0] += 400
                        box["bbox"][2] += 400
                        lines.append(box)
            state, _ = scene(question, [before, after + words("核对信息"), []])
            verification.verify(state, no_model)
            self.assertEqual(state["status"], expected)
        state, _ = scene(
            question, [words("参加场次", "周一"), words("参加场次", "周三"), []]
        )
        verification.verify(state, no_model)
        self.assertEqual(state["status"], "abstained")

    def test_text_only_cannot_claim_corroboration_from_a_title(self):
        state, view = scene(
            "房间预订最初选的场地是什么？",
            [words("房间预订", "未读通知"), words("房间预订", "待办清单"), []],
        )
        self.assertNotEqual(verification.guide(state, view)[0], "enough")
        verification.verify(state, no_model)
        self.assertEqual(state["status"], "abstained")

    def test_field_binding_uses_geometry_ignores_other_columns_and_abstains_on_ties(
        self,
    ):
        label, value = words("场地", "东厅")
        sidebar = {**value, "text": "远处", "bbox": [380, 0, 540, 24]}
        question = "场地是什么？"

        def read(items):
            return verification.target_values(
                [{"reader": "ocr", "regions": items}], question
            )

        for items in ([label, sidebar, value], [value, sidebar, label]):
            self.assertEqual(read(items)["场地"][0][0], "东厅")
        horizontal = {**value, "text": "西厅", "bbox": [138, 0, 240, 24]}
        self.assertEqual(read([horizontal, label])["场地"][0][0], "西厅")
        self.assertEqual(read([label, horizontal, value]), {})
        self.assertEqual(read([value, label, horizontal]), {})
        self.assertEqual(read([label, sidebar]), {})

    def test_cache_requires_matching_frame_version_time_and_bytes(self):
        cache = screen.FrameText(1)
        a = np.zeros((5, 4, 3), dtype=np.uint8)
        b = a.copy()
        b[1, 1, 1] = 2

        def load(rev, t, img):
            return cache.read(rev, Frame(t, t, img))

        with (
            patch.dict(os.environ, {"VIDEOSEEK_OCR_CACHE": "1"}),
            patch(
                "videoseek.screen.recognize", side_effect=lambda _: (words("左侧"), 20)
            ) as recog,
        ):
            x, _, hit = load("a", 0, a)
            self.assertFalse(hit)
            x[0]["text"] = "污染"
            y, _, hit = load("a", 0, a)
            self.assertTrue(hit)
            self.assertEqual(y[0]["text"], "左侧")
            self.assertFalse(load("b", 0, a)[2])
            self.assertFalse(load("a", 0, a)[2])
            self.assertFalse(load("a", 1, a)[2])
            self.assertFalse(load("a", 1, b)[2])
            with patch.dict(os.environ, {"VIDEOSEEK_OCR_CACHE": "0"}):
                self.assertFalse(load("a", 1, b)[2])
            self.assertEqual(recog.call_count, 6)
