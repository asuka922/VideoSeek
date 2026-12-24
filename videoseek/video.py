"""Index a local video once, then search the cached visual features on CPU."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from localization.decode import decode
from localization.signals import signals
from videoseek.features import encode_text, encoder, unit

LIB = Path("data/library")
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def preprocess(frame):
    h, w = frame.shape[:2]
    scale = 224 / min(h, w)
    image = cv2.resize(
        frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC
    )
    y, x = [(s - 224) // 2 for s in image.shape[:2]]
    rgb = image[y : y + 224, x : x + 224, ::-1].astype(np.float32)
    return ((rgb / 255 - MEAN) / STD).transpose(2, 0, 1)


def extract(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps < 1:
        cap.release()
        raise ValueError("Cannot decode this video or read its frame rate")
    frames = []
    features = []

    def flush():
        values = np.stack(frames)
        features.append(encoder("vision").run(None, {"pixel_values": values})[0])
        frames.clear()

    i = sample = 0
    try:
        while cap.grab():
            if i >= round(sample * fps):
                ok, img = cap.retrieve()
                if not ok:
                    raise ValueError("Frame decode failed")
                frames.append(preprocess(img))
                if len(frames) == 8:
                    flush()
                sample += 1
            i += 1
        if frames:
            flush()
    finally:
        cap.release()
    if not features:
        raise ValueError("Empty video")
    feats = np.vstack(features)
    seconds = i / fps
    # Ignore a final fragment shorter than half a second unless it is the only clip.
    bins = max(1, int(np.ceil((seconds - 0.49) / 2)))
    feats = feats[: 2 * bins]
    if len(feats) % 2:
        feats = np.vstack([feats, feats[-1]])
    return unit(feats.reshape(-1, 2, 512).mean(1)), seconds


def index(path):
    LIB.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as file:
        key = hashlib.file_digest(file, "sha256").hexdigest()
    cache = LIB / f"{key}.npy"
    if not cache.exists():
        matrix, duration = extract(path)
        np.save(cache, matrix)
    else:
        duration = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))[
            "duration"
        ]
    entry = {
        "id": key,
        "file": str(path.resolve()),
        "duration": duration,
        "name": path.name,
    }
    cache.with_suffix(".json").write_text(
        json.dumps(entry, ensure_ascii=False), encoding="utf-8"
    )
    return key


def search(matrix, query, model, param, duration, *, text=None):
    tic = time.perf_counter()
    if text is None:
        text = encode_text([query])[0]
    n = len(matrix)
    # 150-second contexts with 50% overlap. Keep the more central estimate at seams.
    starts = list(range(0, max(n - 75, 0), 37)) + [max(n - 75, 0)]
    starts = sorted(set(starts))
    weight = np.zeros(n)
    logits = np.zeros((n, 3), np.float32)
    for start in starts:
        s = signals(matrix[start : start + 75], text)
        block = slice(start, start + len(s))
        if model is None:
            # Keep the adaptive CLIP baseline usable without any fine-tuned weights.
            y = np.stack([s[:, 1], s[:, 1], s[:, 1]], axis=1)
        else:
            import torch

            with torch.inference_mode():
                y = model(
                    torch.from_numpy(s[None]), torch.ones(1, len(s), dtype=torch.bool)
                )[0].numpy()
        w = np.minimum(np.arange(len(s)) + 1, len(s) - np.arange(len(s)))
        logits[block] += y * w[:, None]
        weight[block] += w
    logits /= weight[:, None]
    # Score candidates inside each context to avoid a quadratic long-video grid.
    spans = []
    for start in starts:
        method = "adaptive" if model is None else "joint"
        for a, b, value in decode(logits[start : start + 75], method, param, k=10):
            spans.append([a + 2 * start, min(b + 2 * start, duration), round(value, 3)])
    from localization.decode import iou

    chosen = []
    for item in sorted(spans, key=lambda p: -p[2]):
        if iou(item, [it[:2] for it in chosen]) <= 0.5:
            chosen.append(item)
        if len(chosen) == 5:
            break
    return {
        "query": query,
        "localizer": "adaptive" if model is None else "joint-42",
        "duration": duration,
        "spans": chosen,
        "cosine": np.einsum("ij,j->i", matrix, text).round(5).tolist(),
        "relevance": (1 / (1 + np.exp(-logits[:, 0]))).round(5).tolist(),
        "ms": round((time.perf_counter() - tic) * 1000, 1),
    }


LOCALIZER = Path("models/joint-42.pt")
# Frozen development choices. Custom releases may explicitly pair a new parameter
# with their own weights, without shipping a training report.
JOINT_PARAM = 4.0
ADAPTIVE_PARAM = 0.0


def localizer():
    if not LOCALIZER.is_file():
        return None, ADAPTIVE_PARAM
    import torch

    from localization.network import restore

    torch.set_num_threads(4)
    return restore(LOCALIZER.stem), JOINT_PARAM


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path, nargs="?", default=Path("data/demo.mp4"))
    p.add_argument("--query")
    args = p.parse_args()
    start = time.perf_counter()
    key = index(args.file)
    print("indexed", key, round(time.perf_counter() - start, 2), "s", flush=True)
    if args.query:
        encoder.cache_clear()
        duration = json.loads((LIB / f"{key}.json").read_text(encoding="utf8"))[
            "duration"
        ]
        print(
            search(np.load(LIB / f"{key}.npy"), args.query, *localizer(), duration)[
                "spans"
            ]
        )
