"""Check presented samples against the full decoded timeline, not FPS-derived frame labels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from videoseek.media import duration, opened, read_at, sample, seconds


def measure(path):
    with opened(path) as (container, stream):
        pts = np.array(
            [seconds(f, stream) for f in container.decode(stream) if f.pts is not None]
        )
        length = duration(stream)
        fps = float(stream.average_rate)
    variable = len(set(np.diff(pts).round(4))) > 1
    index = np.arange(int(length))
    original = pts[np.round(index * fps).astype(int).clip(0, len(pts) - 1)]
    truth = pts[np.searchsorted(pts, index + 1.0e-7, side="right").clip(1) - 1]
    with opened(path) as (c, v):
        actual = np.array([s.pts for s in sample(c, v, index)])
    wanted = length * np.array([0.16, 0.5, 0.84])
    ref = pts[np.searchsorted(pts, wanted, side="right").clip(1) - 1]
    cap = cv2.VideoCapture(str(path))
    before = []
    try:
        for t in wanted:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(t * fps), len(pts) - 1))
            ok, _ = cap.read()
            assert ok
            before.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    finally:
        cap.release()
    after = [f.pts for f in read_at(path, wanted.tolist())]
    return (
        "vfr" if variable else "cfr",
        {
            "index_before": np.abs(original - truth),
            "index_after": np.abs(actual - truth),
            "replay_before": np.abs(before - ref),
            "replay_after": np.abs(after - ref),
        },
    )


def main(folder):
    report = {}
    for path in sorted((folder / "videos").glob("*.mp4")):
        key, values = measure(path)
        obj = report.setdefault(key, {"files": 0})
        obj["files"] += 1
        for k, v in values.items():
            obj.setdefault(k, []).extend(v.tolist())
    for group in report.values():
        for key, values in list(group.items()):
            if isinstance(values, list):
                group[key] = {
                    "n": len(values),
                    "exact": sum(x < 0.0001 for x in values),
                    "gt_half_second": sum(x > 0.5 for x in values),
                    "max_seconds": round(max(values), 5),
                }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
