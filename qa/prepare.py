"""Create immutable local benchmark partitions, grouping all reverse and concat variants."""

import collections
import hashlib
import json
import re
import zipfile
from pathlib import Path

from tools.bootstrap import download

ROOT = Path("data/qa")
REV = "c8a67d88a3bc6fd4b2f9ae2f9e112668fbe05722"
BASE = f"https://huggingface.co/datasets/lmms-lab/TempCompass/resolve/{REV}/"


def sources(vid):
    return re.findall(r"\d{5,}", vid)


def components(vids):
    vids = sorted(vids)
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for v in vids:
        a, *others = sources(v)
        for b in others:
            x, y = sorted([root(a), root(b)])
            parent[y] = x
    return {v: root(sources(v)[0]) for v in vids}


def partition(group):
    n = int(hashlib.sha256(("vsqa-v1:" + group).encode()).hexdigest()[:8], 16) % 10
    return "train" if n < 5 else "dev" if n < 7 else "test"


def main():
    import pyarrow.parquet as pq

    download(
        BASE + "multi-choice/test-00000-of-00001.parquet",
        ROOT / "tempcompass.parquet",
        "c4dfa7b87007d83aa2b6e11b1ad7e6a176ab628cefb5e42bd89c913ca73e6a78",
    )
    download(
        BASE + "tempcompass_videos.zip",
        ROOT / "tempcompass.zip",
        "fb7c8a2b742a3d10ae1bd1a6183fb602edb346a4c7fd91c631dba46b753e0f0b",
    )
    rows = pq.read_table(ROOT / "tempcompass.parquet").to_pylist()
    groups = components({x["video_id"] for x in rows})
    (ROOT / "videos").mkdir(exist_ok=True)
    manifest = {
        "revision": REV,
        "dataset": "TempCompass multi-choice, project split",
        "splits": {},
    }
    by_split = collections.defaultdict(list)
    for i, r in enumerate(rows):
        v = r["video_id"]
        q, *opts = r["question"].splitlines()
        y = opts.index(r["answer"])
        opts = [opt.strip() for opt in opts]
        assert all(o[:2] == chr(65 + j) + "." for j, o in enumerate(opts))
        by_split[partition(groups[v])].append(
            {
                "id": i,
                "video": v,
                "group": groups[v],
                "task": r["dim"],
                "q": q.strip(),
                "opts": [opt[2:].strip() for opt in opts],
                "gold": y,
            }
        )
    files = {}
    for split, items in by_split.items():
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items).encode()
        files[split] = data
        manifest["splits"][split] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "videos": len({x["video"] for x in items}),
            "groups": len({x["group"] for x in items}),
            "questions": len(items),
            "tasks": dict(collections.Counter(x["task"] for x in items)),
        }
    dest = ROOT / "manifest.json"
    if dest.exists() and json.loads(dest.read_bytes()) != manifest:
        raise ValueError("split changed")
    with zipfile.ZipFile(ROOT / "tempcompass.zip") as z:
        for vid in groups:
            if not re.fullmatch("[0-9_a-z]+", vid):
                raise ValueError("invalid video id")
            path = ROOT / "videos" / (vid + ".mp4")
            data = z.read("videos/" + path.name)
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)
    for split, data in files.items():
        (ROOT / f"{split}.jsonl").write_bytes(data)
    dest.write_text(json.dumps(manifest, indent=2))
    Path("results/qa").mkdir(exist_ok=True, parents=True)
    Path("results/qa/split.json").write_bytes(dest.read_bytes())
    print(manifest)


def read(split):
    data = (ROOT / f"{split}.jsonl").read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == json.loads((ROOT / "manifest.json").read_bytes())["splits"][split]["sha256"]
    )
    return [json.loads(line) for line in data.splitlines()]


if __name__ == "__main__":
    main()
