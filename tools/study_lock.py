"""Write or verify the local settings and code used before evaluating a held-out split."""

import argparse
import hashlib
import json
from pathlib import Path

from videoseek.assets import sha

PROTOCOL = {
    "natural": {
        "sources": 160,
        "source_split": "test",
        "max_questions_per_source": 3,
        "known": ["uniform6", "clip6", "point6"],
        "gallery": ["uniform6", "point6"],
        "gallery_query": "expanded",
        "reader": "direct",
        "primary": ["point6", "trained"],
        "metric": "correct file, correct choice and cited observed PTS inside a reference interval",
        "seeds": [42, 123, 2026],
    },
    "screen": {
        "groups": 12,
        "reader": "ocr",
        "max_frames": 6,
        "policies": ["uniform", "static", "adaptive"],
        "early_stop": False,
        "deployed": {"policy": "adaptive", "early_stop": True, "screen_reader": "auto"},
        "metric": "same source, ordered text and each cited PTS inside its fact window",
    },
    "multi_object": {
        "groups": 12,
        "reader": "ocr",
        "max_frames": 6,
        "policies": ["static", "adaptive"],
        "early_stop": False,
        "metric": "screen criteria plus requested ID on each cited frame",
    },
}
FILES = (
    "localization/point*.py",
    "localization/selector*.py",
    "localization/decode.py",
    "qa/grounded.py",
    "qa/next_*.py",
    "qa/point_runtime.py",
    "tools/screen_*.py",
    "tools/screen_lab.html",
    "tools/browser.py",
    "tools/chain_audit.py",
    "tools/check_screen_gallery.py",
    "videoseek/choices.py",
    "videoseek/review.py",
    "videoseek/screen.py",
    "videoseek/verification.py",
    "videoseek/controls.py",
    "videoseek/evidence.py",
    "videoseek/features.py",
    "videoseek/media.py",
    "videoseek/jobs.py",
    "videoseek/video.py",
    "videoseek/local_vlm.py",
    "videoseek/moments.py",
    "videoseek/retrieval.py",
    "videoseek/rerank.py",
    "requirements.txt",
    "runtime.json",
)


def snapshot():
    contents = {}
    for pattern in FILES:
        paths = sorted(Path(".").glob(pattern))
        if not paths:
            raise FileNotFoundError(pattern)
        for path in paths:
            contents[path.as_posix()] = hashlib.sha256(
                path.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
    return {
        "protocol": PROTOCOL,
        "files": contents,
        "models": {
            name: sha(Path("models") / name)
            for name in (
                "point.pt",
                "selector.pt",
                "joint-42.pt",
                "vision.onnx",
                "text.onnx",
                "tokenizer.json",
            )
        },
    }


def freeze(path, verify=False):
    record = snapshot()
    if verify:
        old = json.loads(path.read_bytes())
        if old != record:
            changed = []
            for field, items in record.items():
                before = old.get(field, {})
                changed.extend(
                    key
                    for key in items.keys() | before.keys()
                    if items.get(key) != before.get(key)
                )
            raise ValueError(f"study settings changed: {changed}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as out:
            json.dump(record, out, indent=2, sort_keys=True)
    print(
        "verified" if verify else "saved",
        len(record["files"]),
        len(record["models"]),
        sha(path),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true")
    freeze(**vars(p.parse_args()))
