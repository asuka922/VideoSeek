"""Pinned project dependencies. Use 'python tools/bootstrap.py torch' on Windows CPython 3.11."""

import concurrent.futures
import hashlib
import sys
import time
from pathlib import Path

import requests

BASE = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/"
ROOT = Path("models/planner-base")
STEP = 12_000_000


def download(url, target, digest):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with requests.get(
            url, headers={"Range": "bytes=0-1023"}, stream=True, timeout=45
        ) as r:
            r.raise_for_status()
            total = int(r.headers["Content-Range"].split("/")[-1])
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as f:
            f.truncate(total)

        def chunk(a):
            end = min(total, a + STEP)
            for retry in range(6):
                try:
                    with requests.get(
                        url,
                        headers={"Range": f"bytes={a}-{end - 1}"},
                        stream=True,
                        timeout=80,
                    ) as r:
                        if (
                            r.headers.get("Content-Range")
                            != f"bytes {a}-{end - 1}/{total}"
                        ):
                            raise ValueError(
                                (r.status_code, r.headers.get("Content-Range"))
                            )
                        with tmp.open("r+b") as f:
                            f.seek(a)
                            for b in r.iter_content(512 * 1024):
                                f.write(b)
                            if f.tell() != end:
                                raise ValueError("short read")
                    return
                except (requests.RequestException, ValueError) as exc:
                    print("retry", a, str(exc)[:60], flush=True)
                    if retry == 5:
                        raise
                    time.sleep(2**retry)

        with concurrent.futures.ThreadPoolExecutor(10) as pool:
            for i, _ in enumerate(pool.map(chunk, range(0, total, STEP))):
                if i % 10 == 0:
                    print(i * STEP, "/", total, flush=True)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("checksum mismatch")
        tmp.replace(target)
    with target.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("checksum mismatch")
    print(target, "verified", flush=True)


def get_model():
    ROOT.mkdir(exist_ok=True, parents=True)
    for name in [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "generation_config.json",
        "LICENSE",
    ]:
        if (ROOT / name).is_file():
            continue
        res = requests.get(BASE + name, timeout=60)
        res.raise_for_status()
        (ROOT / name).write_bytes(res.content)
    download(
        BASE + "model.safetensors",
        ROOT / "model.safetensors",
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    )


if __name__ == "__main__":
    if "torch" in sys.argv:
        name = "torch-2.7.1+cu126-cp311-cp311-win_amd64.whl"
        download(
            "https://download-r2.pytorch.org/whl/cu126/" + name.replace("+", "%2B"),
            Path("data/wheels") / name,
            "f3af23387ac106b5b01dbef0eb021883e0c00ff4073477b7ce1cbade5ef5038d",
        )
    else:
        get_model()
