"""Paired question accuracy on unseen source groups. Labels are used only for scoring."""

import hashlib
import json

import numpy as np

from tools.check_evidence import paired_delta, ratio

from .fit import MODEL, OUT, dataset, predict
from .signals import NAMES

MODES = ("base", "dense", "combined", "no_motion", "ce_only", "hard", "selected")


def summarize(cases):
    result = {}
    groups = [r["group"] for r in cases]
    for mode in MODES:
        ok = [r[mode] == r["gold"] for r in cases]
        videos = {}
        for r, c in zip(cases, ok, strict=True):
            videos.setdefault(r["video"], []).append(c)
        result[mode] = {
            **ratio(ok),
            "video_macro": round(
                np.mean([np.mean(v) for v in videos.values()]) * 100, 3
            ),
        }
    a = [r["selected"] == r["gold"] for r in cases]
    result["against"] = {
        key: paired_delta(a, [r[key] == r["gold"] for r in cases], groups)
        for key in MODES[:-1]
    }
    return result


def main():
    model = json.loads(MODEL.read_bytes())
    assert NAMES == model["features"]
    assert (
        model["manifest_sha256"]
        == hashlib.sha256((OUT / "split.json").read_bytes()).hexdigest()
    )
    rows, x, mask = dataset("test")
    for key in ["selected", "ce_only", "hard", "no_motion"]:
        scores = predict(x, mask, model[key])
        for row, p in zip(rows, scores.argmax(1).tolist(), strict=True):
            row[key] = p
    out = {
        "protocol": "TempCompass MC, VideoSeek custom source-disjoint split, known video, one answer per question",
        "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        "videos": len({r["video"] for r in rows}),
        "groups": len({r["group"] for r in rows}),
        "all": summarize(rows),
        "tasks": {},
    }
    for name in sorted({r["task"] for r in rows}):
        out["tasks"][name] = summarize([r for r in rows if r["task"] == name])
    for r in rows:
        r["transition"] = (
            ("kept" if r["base"] == r["gold"] else "fixed")
            if r["selected"] == r["gold"]
            else ("regressed" if r["base"] == r["gold"] else "miss")
        )
    (OUT / "report.json").write_text(json.dumps(out, indent=2))
    (OUT / "replay.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )
    print(out["all"])
    for name, summary in out["tasks"].items():
        print(
            name,
            summary["base"]["hits"],
            summary["selected"]["hits"],
            summary["base"]["total"],
        )


if __name__ == "__main__":
    main()
