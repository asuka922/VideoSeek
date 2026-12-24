"""CLIP ViT-B/32 encoding shared between offline training and online inference."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


@lru_cache
def encoder(kind):
    if not Path(f"models/{kind}.onnx").is_file():
        raise ValueError("缺少本地 CLIP 权重，请先运行 python -m tools.fetch")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(
        f"models/{kind}.onnx", opts, providers=["CPUExecutionProvider"]
    )


@lru_cache
def tokenizer():
    if not Path("models/tokenizer.json").is_file():
        raise ValueError("缺少本地分词器，请先运行 python -m tools.fetch")
    return Tokenizer.from_file("models/tokenizer.json")


def encode_text(sentences):
    items = [x.ids for x in tokenizer().encode_batch(sentences)]
    width = max(map(len, items))
    if width > 77:
        raise ValueError("CLIP query exceeds 77 tokens")
    ids = np.array([row + [0] * (width - len(row)) for row in items], np.int64)
    return unit(encoder("text").run(None, {"input_ids": ids})[0])


def records(split):
    return [
        json.loads(line)
        for line in Path(f"data/{split}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if __name__ == "__main__":
    rows = records("train") + records("val")
    rows.sort(key=lambda r: len(r["query"]))
    vectors = []
    for i in range(0, len(rows), 64):
        vectors.append(encode_text([r["query"] for r in rows[i : i + 64]]))
        if i % 640 == 0:
            print(i, flush=True)
    np.savez("data/text.npz", ids=[r["qid"] for r in rows], vectors=np.vstack(vectors))
