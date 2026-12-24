"""Audit pinned artifacts and transfer an explicit, small set of trained files locally."""

import argparse
import json
import shutil
from pathlib import Path

from videoseek.assets import (
    GROUPS,
    PROFILES,
    RELEASE,
    TRAINED,
    inventory,
    manifest,
    sha,
)


def verify(root, reference, groups):
    expected = {k for group in groups for k in GROUPS[group]}
    failures = {}
    for name in sorted(expected):
        row = reference["files"].get(name)
        path = root / name
        if row is None:
            failures[name] = "unlisted"
        elif not path.is_file():
            failures[name] = "missing"
        elif path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            failures[name] = "changed"
    return {"checked": len(expected), "failures": failures}


def transfer(source, destination, reference):
    """Copy only known paths. Never replace a local model with different bytes."""
    groups = (*TRAINED, "point") if "point.pt" in reference["files"] else TRAINED
    audit = verify(source, reference, groups)
    if audit["failures"]:
        raise ValueError(audit["failures"])
    names = [name for k in groups for name in GROUPS[k]]
    for name in names:
        target = destination / name
        if target.exists() and sha(target) != reference["files"][name]["sha256"]:
            raise FileExistsError("Back up this local weight first: " + name)
    for name in names:
        target = destination / name
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with (source / name).open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out)
    report = verify(destination, reference, groups)
    if report["failures"]:
        raise ValueError(report["failures"])
    return report


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("status")
    check = sub.add_parser("verify")
    check.add_argument("profile", choices=PROFILES, default="full", nargs="?")
    for name in ("export", "install", "snapshot"):
        sub.add_parser(name).add_argument("path", type=Path)
    args = p.parse_args()
    models = Path("models")
    if args.action == "status":
        result = inventory()
    elif args.action == "verify":
        result = verify(
            models, json.loads(RELEASE.read_bytes()), PROFILES[args.profile]
        )
    elif args.action == "snapshot":
        result = manifest()
        with args.path.open("x", encoding="utf8") as f:
            print(json.dumps(result, indent=2), file=f)
    elif args.action == "export":
        args.path.mkdir(parents=True, exist_ok=False)
        groups = (*TRAINED, "point") if (models / "point.pt").is_file() else TRAINED
        table = manifest(groups=groups)
        result = transfer(models, args.path, table)
        (args.path / "manifest.json").write_text(json.dumps(table, indent=2))
    else:
        table = json.loads((args.path / "manifest.json").read_bytes())
        if (
            table["version"] != "4.0"
            or table["selector_format"] != 1
            or table["locator"] != {"name": "joint-42", "decode": 4.0}
        ):
            raise ValueError("Incompatible runtime")
        result = transfer(args.path, models, table)
    print(json.dumps(result, indent=2))
    if result.get("failures"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
