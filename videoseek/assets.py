"""Local model inventory. Inspect filesystem metadata only on the HTTP readiness path."""

import hashlib
import json
from pathlib import Path

from tools.fetch_vlm import FILES
from videoseek.screen import bundled

RELEASE = Path("runtime.json")
CPU_BACKENDS = (
    "alderlake",
    "cannonlake",
    "cascadelake",
    "cooperlake",
    "haswell",
    "icelake",
    "ivybridge",
    "piledriver",
    "sandybridge",
    "sapphirerapids",
    "skylakex",
    "sse42",
    "x64",
    "zen4",
)
GROUPS = {
    "clip": ["tokenizer.json", "vision.onnx", "text.onnx"],
    "runner": [
        "runner/llama-server.exe",
        "runner/llama.dll",
        "runner/ggml.dll",
        "runner/ggml-base.dll",
        "runner/mtmd.dll",
        "runner/llama-common.dll",
        "runner/ggml-vulkan.dll",
        "runner/libomp140.x86_64.dll",
        "runner/ggml-rpc.dll",
        *(f"runner/ggml-cpu-{k}.dll" for k in CPU_BACKENDS),
    ],
    "vlm": ["qwen/" + name for name, _, _ in FILES],
    "locator": ["joint-42.pt"],
    "moments": ["selector.pt"],
    "files": ["catalog-ranker.json"],
    "review": ["review-policy.json"],
    "planner": [
        "planner-base/config.json",
        "planner-base/model.safetensors",
        "planner-base/tokenizer.json",
        "planner-base/tokenizer_config.json",
    ],
    "adapter": ["tool-lora/adapter_config.json", "tool-lora/adapter_model.safetensors"],
    "quiz": ["qa-verifier.json", "qa-risk.json"],
    "point": ["point.pt"],
}
TRAINED = ("locator", "moments", "files", "review", "adapter", "quiz")
PROFILES = {
    "search": ["clip"],
    "quick": ["clip", "runner", "vlm"],
    "trained": list(TRAINED),
    "point": ["point"],
    "full": list(GROUPS),
}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inventory(root=Path("models")):
    groups = {}
    for key, names in GROUPS.items():
        missing = [name for name in names if not (root / name).is_file()]
        groups[key] = {"ready": not missing, "missing": missing}
    ocr = bool(bundled())

    def has(key):
        return groups[key]["ready"]

    profiles = {
        profile: all(has(k) for k in keys) for profile, keys in PROFILES.items()
    }
    return {
        "profiles": profiles,
        "groups": groups,
        "ocr": ocr,
        "default_planner": "hybrid",
        "planner_ready": has("planner") and has("adapter"),
        "localizer": "joint-42" if has("locator") else "adaptive",
        "moment_ranker": "selector"
        if has("locator") and has("moments")
        else "distinct_sources",
        "release": json.loads(RELEASE.read_bytes())["version"]
        if RELEASE.exists()
        else None,
    }


def manifest(root=Path("models"), *, groups=GROUPS):
    files = {}
    for key in groups:
        for name in GROUPS[key]:
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(name)
            files[name] = {
                "group": key,
                "bytes": path.stat().st_size,
                "sha256": sha(path),
            }
    return {
        "version": "4.0",
        "locator": {"name": "joint-42", "decode": 4.0},
        "selector_format": 1,
        "files": files,
    }
