"""Set up the official Windows x64 Vulkan build inside the project."""

import hashlib
import io
import zipfile
from pathlib import Path

import requests

URL = "https://github.com/ggml-org/llama.cpp/releases/download/b9100/llama-b9100-bin-win-vulkan-x64.zip"
DIGEST = "c0acfecaac23c8204471676915f445fe80b4d8cd98dbbf66ecb4df32e9886827"

if __name__ == "__main__":
    root = Path("models/runner")
    root.mkdir(parents=True, exist_ok=True)
    res = requests.get(URL, timeout=90)
    res.raise_for_status()
    if hashlib.sha256(res.content).hexdigest() != DIGEST:
        raise ValueError("llama.cpp SHA256 mismatch")
    with zipfile.ZipFile(io.BytesIO(res.content)) as z:
        for record in z.infolist():
            name = Path(record.filename).name
            if (
                name == "llama-server.exe"
                or name.endswith(".dll")
                or name.upper().startswith("LICENSE")
            ):
                (root / name).write_bytes(z.read(record))
    print("Runner verified", (root / "llama-server.exe").is_file())
