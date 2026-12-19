"""Download pinned official Qwen weights, verifying both artifacts before use."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/"
FILES = [
    (
        "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
        1107409952,
        "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
    ),
    (
        "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
        445053216,
        "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
    ),
]
DIR = Path("models/qwen")
STEP = 12_000_000


def fetch(name, length, expected):
    DIR.mkdir(exist_ok=True, parents=True)
    target = DIR / name
    tmp = DIR / (name + ".part")

    def chunk(start):
        end = min(length, start + STEP)
        for attempt in range(5):
            try:
                with requests.get(
                    BASE + name,
                    headers={"Range": f"bytes={start}-{end - 1}"},
                    stream=True,
                    timeout=75,
                ) as r:
                    if (
                        r.status_code != 206
                        or r.headers.get("content-range")
                        != f"bytes {start}-{end - 1}/{length}"
                    ):
                        raise ValueError(f"Bad range response {r.status_code}")
                    with tmp.open("r+b") as f:
                        f.seek(start)
                        for b in r.iter_content(262144):
                            f.write(b)
                        if f.tell() != end:
                            raise ValueError("Short read")
                return
            except (requests.RequestException, ValueError) as e:
                if attempt == 4:
                    raise
                print(start, str(e)[:65], flush=True)
                time.sleep(2**attempt)

    if not target.exists():
        with tmp.open("wb") as f:
            f.truncate(length)
        with ThreadPoolExecutor(8) as pool:
            for i, _ in enumerate(pool.map(chunk, range(0, length, STEP))):
                if i % 10 == 0:
                    print(name, i, flush=True)
    with (target if target.exists() else tmp).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("SHA256 mismatch")
    if not target.exists():
        tmp.replace(target)
    print(name, "verified", flush=True)


if __name__ == "__main__":
    for item in FILES:
        fetch(*item)
