import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from tools.integrity import verify

URL = "https://huggingface.co/datasets/dpaul06/QVHighlights_preprocessed/resolve/6524f98c3bf46b2975303bd70e96fb1a7de9b18b/moment_detr_features.tar.gz"
TOTAL = 8122826097
STEP = 10000000


def chunk(a):
    path = Path(f"data/chunks/{a}")
    end = min(a + STEP, TOTAL)
    if path.exists() and path.stat().st_size == end - a:
        verify(path)
        return
    for retry in range(5):
        try:
            with requests.get(
                URL, headers={"Range": f"bytes={a}-{end - 1}"}, stream=True, timeout=60
            ) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {a}-{end - 1}/{TOTAL}"
                ):
                    raise ValueError((r.status_code, r.headers.get("Content-Range")))
                with path.with_suffix(".part").open("wb") as out:
                    for b in r.iter_content(262144):
                        out.write(b)
                    if out.tell() != end - a:
                        raise ValueError("size mismatch")
                path.with_suffix(".part").replace(path)
                verify(path)
            return
        except Exception as e:
            print(a, str(e)[:100], flush=True)
            if retry == 4:
                raise
            time.sleep(2**retry)


def download(first=7230000000, end=TOTAL):
    Path("data/chunks").mkdir(exist_ok=True, parents=True)
    start = time.time()
    with ThreadPoolExecutor(10) as pool:
        for i, job in enumerate(
            as_completed([pool.submit(chunk, a) for a in range(first, end, STEP)])
        ):
            job.result()
            print(i + 1, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    download()
