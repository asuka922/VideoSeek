"""Verify public input bytes before loading them."""

import json
from hashlib import file_digest
from pathlib import Path

EXPECTED = json.loads(Path("checksums.json").read_text())


def verify(path):
    with path.open("rb") as f:
        got = file_digest(f, "sha256").hexdigest()
    if got != EXPECTED[path.as_posix()]:
        raise ValueError(
            f"SHA256 mismatch for {path}. Check source/version and re-fetch."
        )
