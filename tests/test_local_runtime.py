import hashlib
import io
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from filelock import Timeout

from tools import library, runtime
from videoseek import assets, media, screen, verification
from videoseek.evidence import fingerprint
from videoseek.jobs import Queue
from videoseek.retrieval import Engine


class LocalRuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)

    def test_vfr_uses_real_display_time_and_held_frames(self):
        video = self.home / "timeline.mp4"
        with av.open(str(video), "w") as output:
            stream = output.add_stream("libx264", rate=10)
            stream.width = 80
            stream.height = 60
            stream.pix_fmt = "yuv420p"
            stream.options = {"bf": "0", "threads": "1"}
            for at, value in [(0, 20), (4, 70), (21, 130), (52, 210), (63, 245)]:
                frame = av.VideoFrame.from_ndarray(
                    np.full((60, 80, 3), value, np.uint8), format="bgr24"
                )
                frame.time_base = Fraction(1, 10)
                frame.pts = at
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        frames = media.read_at(video, [5.4, 0.3, 1.0, 2.1, 0.3])
        self.assertEqual([v.pts for v in frames], [5.2, 0, 0.4, 2.1, 0])
        self.assertGreater(frames[0].bgr.mean(), 190)
        with media.opened(video) as (container, stream):
            frames = list(media.sample(container, stream, range(7)))
            self.assertEqual([v.pts for v in frames], [0, 0.4, 0.4, 2.1, 2.1, 2.1, 5.2])
        for points in ([], [float("nan")], [-1], [20]):
            with self.assertRaises(ValueError):
                media.read_at(video, points)

    def test_index_terms_are_normalized_and_not_citations(self):
        base = {"text_terms": list(screen.terms("文件设置 会员设置 Demo-104"))}
        self.assertEqual(screen.terms("ＤｅＭＯ-104"), screen.terms("demo-104"))
        library_entries = {"a": base, "b": base, "c": {}, "d": {}, "e": {}, "f": {}}
        self.assertEqual(screen.shortlist(library_entries, "会员设置结果"), ["a", "b"])
        self.assertEqual(screen.shortlist(library_entries, "打开 demo-104"), ["a", "b"])
        self.assertFalse(screen.shortlist(library_entries, "音量大小"))
        self.assertFalse(
            screen.shortlist({k: base for k in library_entries}, "会员设置结果")
        )
        self.assertFalse(any("设置" in token for token in base["text_terms"]))
        with patch.object(screen, "bundled", return_value={}):
            self.assertEqual(
                screen.index_terms(
                    "missing", 40, {"samples": 40, "change_ratio": 0.15}
                ),
                {},
            )

    def test_literal_presence_requires_an_affirmative_exact_object(self):
        check = verification.literal_presence
        for text in ("公交站牌，背景是一片草地。", "远处可见公交站牌。"):
            self.assertEqual(
                check("画面里有没有公交站牌？", text), "画面中可见公交站牌"
            )
        for text in (
            "公交站牌模型放在桌上。",
            "没有公交站牌。",
            "可能有公交站牌。",
            "店招写着公交站牌。",
        ):
            self.assertIsNone(check("画面里有没有公交站牌？", text))
        self.assertIsNone(check("公交站牌写了什么？", "公交站牌，背景是一片草地。"))

    def test_terminal_dedup_does_not_drop_conflict(self):
        rows = [{"lines": ["导出失败", "项目导出失败，请重试"]}]
        self.assertEqual(
            [w for w, _ in verification.terminal_words(rows, "操作结果")], ["导出失败"]
        )
        rows[0]["lines"].append("上传成功")
        self.assertEqual(len(verification.terminal_words(rows, "操作结果")), 2)
        row = {"id": "E1", "video": "a", "lines": rows[0]["lines"], "regions": []}
        state = {"question": "操作结果", "goal": "result", "trace": []}
        verification.screen_proof(state, None, [row])
        self.assertEqual(state["status"], "abstained")
        self.assertIn("多个", state["answer"])

    def test_first_lookup_cannot_stop_on_a_title_with_a_neighboring_notification(self):
        def region(text, top):
            return {"text": text, "bbox": [10, top, 150, top + 20], "confidence": 0.99}

        observed = {
            "id": "E1",
            "video_id": "x",
            "need": "more",
            "frames": [2.0, 11.0, 20.0],
            "observations": ["打开申请", "证件类型", ""],
            "ocr": [
                [region("打开申请", 0), region("未读通知", 35)],
                [region("证件类型", 0), region("学生证", 35), region("核对信息", 85)],
                [],
            ],
        }
        state = {
            "question": "打开申请里最初选的证件类型是什么？",
            "goal": "first",
            "screen": True,
            "evidence": [observed],
        }
        self.assertEqual(verification.guide(state, observed)[0], "earlier")
        observed["ocr"][0] = [region("证件类型", 0), region("工作证", 35)]
        observed["observations"][0] = "证件类型 工作证"
        self.assertEqual(verification.guide(state, observed), ("enough", 2.0))

    def test_real_manifest_and_private_export(self):
        release = json.loads(assets.RELEASE.read_bytes())
        self.assertEqual(
            set(release["files"]), {p for v in assets.GROUPS.values() for p in v}
        )
        self.assertIn("runner/ggml-vulkan.dll", release["files"])
        partial = assets.inventory(self.home)
        self.assertFalse(partial["profiles"]["quick"])
        for group in assets.TRAINED:
            for name in assets.GROUPS[group]:
                p = self.home / "src" / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(name.encode())
        spec = assets.manifest(self.home / "src", groups=assets.TRAINED)
        spec["files"]["irrelevant.mp4"] = {"bytes": 0}
        result = runtime.transfer(self.home / "src", self.home / "dst", spec)
        self.assertFalse(result["failures"])
        self.assertFalse((self.home / "dst" / "irrelevant.mp4").exists())
        target = self.home / "dst" / assets.GROUPS["moments"][0]
        target.write_bytes(b"different")
        with self.assertRaises(FileExistsError):
            runtime.transfer(self.home / "src", self.home / "dst", spec)
        self.assertEqual(target.read_bytes(), b"different")

    def test_restore_rebuild_and_failure_preserve_video(self):
        jobs = Queue(self.home)
        jobs.setup()
        key = jobs.submit(io.BytesIO(b"example"), "demo.mp4")["id"]
        path = jobs.media / (key + ".mp4")
        with patch("videoseek.video.extract", return_value=(np.ones((4, 512)), 8.0)):
            jobs.process(jobs.claim())
        engine = Engine(jobs)
        rev = fingerprint(engine, key)
        self.assertEqual(len(library.maintain(self.home, "list")), 1)
        with jobs.running(), self.assertRaises(Timeout):
            library.maintain(self.home, "remove", key)
        library.maintain(self.home, "remove", key)
        self.assertFalse(jobs.library())
        self.assertEqual(path.read_bytes(), b"example")
        library.maintain(self.home, "restore", key)
        self.assertNotEqual(rev, fingerprint(engine, key))
        with patch("videoseek.video.extract", return_value=(np.zeros((8, 512)), 16.0)):
            library.maintain(self.home, "rebuild", key)
        self.assertEqual(jobs.entry(key)["duration"], 16.0)
        self.assertEqual(np.load(jobs.lib / (key + ".npy")).shape, (8, 512))
        original = library.atomic

        def fail_meta(file, write):
            if file.suffix == ".json":
                raise OSError("full")
            return original(file, write)

        with (
            patch("tools.library.atomic", side_effect=fail_meta),
            patch("videoseek.video.extract", return_value=(np.ones((2, 512)), 4.0)),
            self.assertRaises(OSError),
        ):
            library.maintain(self.home, "rebuild", key)
        self.assertEqual(jobs.entry(key)["duration"], 16.0)
        self.assertEqual(np.load(jobs.lib / (key + ".npy")).shape, (8, 512))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), key)
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            library.maintain(self.home, "rebuild", key)
