"""Make a local, non-overwriting experiment archive. No videos, user library or model binaries."""

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path("data/qa/snapshots")
PATTERNS = (
    "results/qa/*.json",
    "results/qa/*.jsonl",
    "results/qa/tests.txt",
    "models/qa-*.json",
    "qa/*.py",
    "tools/*.py",
    "videoseek/*.py",
    "workflows/*.py",
    "tests/*.py",
    "data/qa/manifest.json",
    "data/qa/*.jsonl",
    "web/index.html",
    "requirements.txt",
    "benchmarks/summary.json",
    "README.md",
)


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(folder):
    manifest = json.loads((folder / "snapshot.json").read_bytes())
    for name, expected in manifest["sha256"].items():
        file = (folder / name).resolve()
        if not file.is_relative_to(folder.resolve()) or digest(file) != expected:
            raise ValueError(f"Archive integrity error: {name}")
    print(f"Verified {len(manifest['sha256'])} files in {folder}")


def save(folder):
    files = sorted(
        {p for pattern in PATTERNS for p in Path(".").glob(pattern) if p.is_file()}
    )
    if not (
        Path("results/qa/report.json") in files
        and Path("models/qa-verifier.json") in files
    ):
        raise FileNotFoundError("Run from project root after evaluating the verifier")
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for src in files:
        dest = folder / src
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(src, dest)
        hashes[src.as_posix()] = digest(src)
    meta = {
        "created": datetime.now().astimezone().isoformat(),
        "python": sys.version,
        "sha256": hashes,
    }
    (folder / "snapshot.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8"
    )
    verify(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name", nargs="?", default=datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.name):
        parser.error("Use a short alphanumeric run name, '-' and '_' are accepted.")
    folder = ROOT / args.name
    if args.verify:
        verify(folder)
    else:
        save(folder)


if __name__ == "__main__":
    main()
