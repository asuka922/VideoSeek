"""Second visual reading. Rotate options and invert the permutation before scoring."""

import base64
import json
import time
from pathlib import Path

from .cache import CACHE
from .prepare import read
from .vision import predict

REVIEW = "Eight video frames are in time order: read the top row left to right, then the bottom row left to right. Pay attention to changes in position, events and motion over time. Select the most accurate answer to the visual question. Output ONLY one option letter."


def review(image, q, opts):
    out = predict(image, q, opts[1:] + opts[:1], REVIEW)
    out["pick"] = (out["pick"] + 1) % len(opts)
    out["logits"] = out["logits"][-1:] + out["logits"][:-1]
    return out


def main():
    start = time.monotonic()
    for split in ("train", "dev", "test"):
        path = Path(f"results/qa/dense-{split}.jsonl")
        seen = (
            {json.loads(line)["id"] for line in path.read_bytes().splitlines()}
            if path.exists()
            else set()
        )
        with path.open("a", encoding="utf8") as f:
            for item in sorted(read(split), key=lambda q: q["video"]):
                if item["id"] in seen:
                    continue
                key = item["video"]
                if not (CACHE / (key + ".npz")).exists():
                    raise ValueError("Run python -m qa.cache first: missing " + key)
                image = base64.b64encode((CACHE / (key + ".jpg")).read_bytes()).decode()
                out = review(image, item["q"], item["opts"])
                f.write(json.dumps({"id": item["id"], "video": key, **out}) + "\n")
                f.flush()
                seen.add(item["id"])
                if len(seen) % 100 == 0 or len(seen) == 1:
                    print(
                        split, len(seen), round(time.monotonic() - start, 1), flush=True
                    )


if __name__ == "__main__":
    main()
