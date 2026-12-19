"""Cache model inputs for the public corpus only."""

import base64

import cv2
import numpy as np

from .motion import inspect
from .prepare import ROOT, read

CACHE = ROOT / "features"


def main():
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        for i, v in enumerate(sorted({r["video"] for r in read(split)})):
            target = CACHE / (v + ".npz")
            if target.exists():
                continue
            vec, flow, ts, image = inspect(ROOT / "videos" / (v + ".mp4"))
            (CACHE / (v + ".jpg")).write_bytes(base64.b64decode(image))
            np.savez(target, vec=vec, flow=flow, ts=ts)
            if i % 25 == 0:
                print(split, i, flush=True)


if __name__ == "__main__":
    main()
