"""Run the frozen vision model once per question. Save raw observations only."""

import json
import time
from pathlib import Path

from .prepare import ROOT, read
from .vision import frame_strip, predict


def main():
    start = time.perf_counter()
    for split in ("train", "dev", "test"):
        path = Path(f"results/qa/vlm-{split}.jsonl")
        seen = (
            {json.loads(line)["id"] for line in path.read_bytes().splitlines()}
            if path.exists()
            else set()
        )
        last = None
        with path.open("a", encoding="utf8") as f:
            for item in sorted(read(split), key=lambda q: q["video"]):
                if item["id"] in seen:
                    continue
                key = item["video"]
                if key != last:
                    pic, ts = frame_strip(ROOT / "videos" / (key + ".mp4"))
                    last = key
                out = predict(pic, item["q"], item["opts"])
                f.write(
                    json.dumps({"id": item["id"], "video": key, "frames": ts, **out})
                    + "\n"
                )
                f.flush()
                seen.add(item["id"])
                if len(seen) <= 2 or len(seen) % 50 == 0:
                    print(
                        split,
                        len(seen),
                        round(time.perf_counter() - start, 2),
                        out,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
