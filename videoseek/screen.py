"""Read on-screen labels locally. Missing optional assets never trigger a remote download."""

import hashlib
import importlib.util
import math
import os
import re
import threading
import time
import unicodedata
from collections import Counter, OrderedDict
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import cv2

WEIGHTS = {"Det": "PP-OCRv6_det_small.onnx", "Rec": "PP-OCRv6_rec_small.onnx"}
LOCK = threading.Lock()


def bundled():
    spec = importlib.util.find_spec("rapidocr")
    if spec is None or not spec.origin:
        return {}
    root = Path(spec.origin).parent / "models"
    paths = {k: root / v for k, v in WEIGHTS.items()}
    return paths if all(p.is_file() for p in paths.values()) else {}


@lru_cache(maxsize=1)
def reader():
    paths = bundled()
    if not paths:
        raise RuntimeError("本地文字识别模型不可用")
    from rapidocr import RapidOCR

    return RapidOCR(
        params={
            "Global.log_level": "error",
            "Global.use_cls": False,
            "EngineConfig.onnxruntime.intra_op_num_threads": 3,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            **{f"{k}.model_path": str(v) for k, v in paths.items()},
        }
    )


def recognize(image, width=1280):
    h, w = image.shape[:2]
    ratio = min(1.0, width / w, 1080 / h)
    if ratio < 1:
        image = cv2.resize(
            image,
            (max(1, round(w * ratio)), max(1, round(h * ratio))),
            interpolation=cv2.INTER_AREA,
        )
    with LOCK:
        result = reader()(image)
    lines = []
    if result.txts is not None:
        for raw, score, box in zip(
            result.txts, result.scores, result.boxes, strict=True
        ):
            text = " ".join(raw.split())[:96]
            if not text or not math.isfinite(float(score)) or score < 0.63:
                continue
            x1, y1 = box.min(0) / ratio
            x2, y2 = box.max(0) / ratio
            lines.append(
                {
                    "text": text,
                    "confidence": round(float(score), 3),
                    "bbox": [round(float(v)) for v in (x1, y1, x2, y2)],
                }
            )
            if len(lines) >= 48:
                break
    return lines, int(image.shape[0] * image.shape[1])


class FrameText:
    """Small per-engine OCR cache. A lookup still requires decoding exactly that frame."""

    def __init__(self, limit=128):
        self.limit = limit
        self.lock = threading.Lock()
        self.items = OrderedDict()

    def read(self, revision, item):
        if not self.limit or os.environ.get("VIDEOSEEK_OCR_CACHE") == "0":
            return (*recognize(item.bgr), False)
        buf = memoryview(item.bgr)
        key = (
            revision,
            item.pts,
            item.bgr.shape,
            hashlib.sha256(buf if buf.c_contiguous else buf.tobytes()).digest(),
        )
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                lines, pixels = self.items[key]
                return deepcopy(lines), pixels, True
        lines, pixels = recognize(item.bgr)
        with self.lock:
            self.items[key] = (deepcopy(lines), pixels)
            while len(self.items) > self.limit:
                self.items.popitem(last=False)
        return lines, pixels, False


def terms(text):
    """Content terms only. Keep a digest rather than copying full OCR transcripts into the catalog."""
    text = unicodedata.normalize("NFKC", text).casefold()
    values = set()
    for word in re.findall(r"[\u3400-\u9fff]+|[a-z0-9][a-z0-9_-]+", text):
        if word[0].isascii():
            values.add(word)
        else:
            for n in (2, 3, 4):
                values.update(word[i : i + n] for i in range(len(word) - n + 1))
    return {hashlib.sha256(v.encode()).hexdigest()[:20]: min(len(v), 4) for v in values}


def index_terms(path, duration, info):
    """Two low-frequency samples can route a question. They are never answer evidence."""
    if (
        info["samples"] < 5
        or info["change_ratio"] > 0.45
        or os.environ.get("VIDEOSEEK_OCR_INDEX") == "0"
        or not bundled()
    ):
        return {}
    from videoseek.media import read_at

    start = time.perf_counter()
    pixels = 0
    found = {}
    try:
        for item in read_at(path, [duration * 0.25, duration * 0.60]):
            lines, size = recognize(item.bgr, width=896)
            pixels += size
            for line in lines:
                if line["confidence"] >= 0.80:
                    found.update(terms(line["text"]))
    except (OSError, RuntimeError, ValueError, ImportError, cv2.error):
        return {"text_index": "unavailable"}
    return {
        "text_index": "ocr-grams-v1",
        "text_terms": sorted(found)[:768],
        "index_ocr_pixels": pixels,
        "index_ocr_frames": 2,
        "index_ocr_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def shortlist(library, question, limit=3):
    if len(library) <= limit:
        return []
    query = terms(question)
    matches = {
        key: query.keys() & set(v.get("text_terms", ())) for key, v in library.items()
    }
    counts = Counter(t for words in matches.values() for t in words)
    total = len(library)
    scores = {}
    for key, words in matches.items():
        useful = [t for t in words if counts[t] <= max(2, total // 3)]
        if sum(query[t] - 1 for t in useful) < 3:
            continue
        scores[key] = sum(
            (query[t] - 1) * math.log((total + 1) / counts[t]) for t in sorted(useful)
        )
    if not scores:
        return []
    # Avoid discarding other plausible sources based on an isolated short token.
    best = max(scores.values())
    return [
        key
        for key in sorted(scores, key=lambda k: (-scores[k], k))
        if scores[key] >= 0.35 * best
    ][:limit]
