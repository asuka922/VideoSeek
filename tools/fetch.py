import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from tools.integrity import verify

REPO = "https://raw.githubusercontent.com/jayleicn/moment_detr/main/"
CLIP = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
SAMPLE = "RoripwjYFp8_60.0_210.0.mp4"
URLS = {
    **{
        f"data/{split}.jsonl": REPO + f"data/highlight_{split}_release.jsonl"
        for split in ("train", "val")
    },
    "data/demo.mp4": REPO + "run_on_video/example/" + SAMPLE,
    "data/demo.jsonl": REPO + "run_on_video/example/queries.jsonl",
    "models/tokenizer.json": CLIP + "tokenizer.json",
    **{
        f"models/{kind}.onnx": CLIP + f"onnx/{kind}_model.onnx"
        for kind in ("vision", "text")
    },
}


def fetch(pair):
    file, url = pair
    path = Path(file)
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp = path.with_name(path.name + ".part")
        with requests.get(url, stream=True, timeout=60) as r, tmp.open("wb") as out:
            r.raise_for_status()
            for block in r.iter_content(1024 * 512):
                out.write(block)
            if "Content-Length" in r.headers and "Content-Encoding" not in r.headers:
                assert out.tell() == int(r.headers["Content-Length"])
        tmp.replace(path)
    verify(path)
    print(file, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clip-only",
        action="store_true",
        help="only fetch CLIP files for the recording demo",
    )
    args = parser.parse_args()
    targets = [
        pair
        for pair in URLS.items()
        if not args.clip_only or pair[0].startswith("models/")
    ]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, targets))
