"""Prepare a source-sampled NExT-GQA benchmark locally. No media are published.

Each video is selected before inference by a stable hash of its id. Only the video
stream is remuxed. The official answer text and temporal windows stay in a separate
file used exclusively for offline scoring.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import requests

from videoseek import media

ANNOTATION = "63772e0256ad9e34b83d6a108f1ba2041b924607"
MIRROR = "3fc4ace54d7566f46145ec29138e912e557ae870"
RAW = (
    f"https://raw.githubusercontent.com/doc-doc/NExT-GQA/{ANNOTATION}/datasets/nextgqa"
)
HF = "https://huggingface.co"
REPO = "shuzhig/nextgqa"
SEED = "videoseek-next-2026"
SPLITS = {"dev": ("val", 48), "fit": ("val", 240), "report": ("test", 160)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def body(url, limit):
    for attempt in range(4):
        try:
            with requests.get(url, timeout=(12, 90), stream=True) as r:
                r.raise_for_status()
                data = bytearray()
                for chunk in r.iter_content(256 * 1024):
                    data.extend(chunk)
                    if len(data) > limit:
                        raise ValueError("file larger than manifest limit")
                return bytes(data), r.links.get("next", {}).get("url")
        except requests.RequestException as exc:
            error = type(exc).__name__
            if exc.response is not None:
                error += f" HTTP {exc.response.status_code}"
            if attempt < 3:
                time.sleep(2**attempt)
    # Never log temporary redirect URLs.
    raise OSError(error)


def inventory():
    url = f"{HF}/api/datasets/{REPO}/tree/{MIRROR}/videos"
    out = {}
    while url:
        if not url.startswith(f"{HF}/api/datasets/{REPO}/tree/"):
            raise ValueError("unexpected dataset pagination")
        buf, url = body(url, 4 * 1024**2)
        for row in json.loads(buf):
            filename = Path(row["path"])
            if filename.suffix == ".mp4" and filename.stem.isnumeric():
                out[filename.stem] = {"bytes": row["size"], "hash": row["lfs"]["oid"]}
    return out


def selected(rows, count, skip=0, per_source=3):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["video_id"]].append(row)

    def order(key):
        return digest(f"{SEED}-{key}".encode())

    ids = sorted(by_id, key=order)[skip : skip + count]
    if len(ids) != count:
        raise ValueError("insufficient unique sources")
    return {
        key: sorted(by_id[key], key=lambda row: order(key + "-" + row["qid"]))[
            :per_source
        ]
        for key in ids
    }


def annotation(row, record):
    key = row["video_id"]
    qid = row["qid"]
    options = [row["a" + str(i)] for i in range(5)]
    truth = row["answer"]
    # The official CSV gives a string, not an answer index. Preserve every
    # identical option in the input and accept exact text matches in the scorer.
    valid = ["ABCDE"[i] for i, text in enumerate(options) if text == truth]
    if not valid:
        raise ValueError(f"missing reference {key}:{qid}")
    raw = record["location"][qid]
    if not raw or not all(-0.1 <= lo <= hi and hi >= 0 for lo, hi in raw):
        raise ValueError("invalid reference time")
    # One annotator tick before zero cannot overlap a displayed negative PTS.
    windows = [[max(0, lo) if lo < 0 else lo, hi] for lo, hi in raw]
    item = {
        "id": key + "-" + qid,
        "video": key,
        "question": row["question"],
        "options": options,
    }
    label = {
        "id": item["id"],
        "video": key,
        "gold": valid[0],
        **({"equivalent": valid} if len(valid) > 1 else {}),
        **({"raw_windows": raw} if raw != windows else {}),
        "windows": windows,
        "kind": row["type"],
    }
    return item, label


def fetch_video(directory, key, meta):
    file = directory / (key + ".mp4")
    receipt = directory / (key + ".json")
    if receipt.exists():
        row = json.loads(receipt.read_bytes())
        if (
            row["hash"] != meta["hash"]
            or digest(file.read_bytes()) != row["silent_hash"]
        ):
            raise ValueError(f"local checksum mismatch {key}")
        return row
    url = f"{HF}/datasets/{REPO}/resolve/{MIRROR}/videos/{key}.mp4"
    if meta["bytes"] > 100 * 1024**2:
        raise ValueError("source over 100 MiB")
    buf, _ = body(url, meta["bytes"])
    if digest(buf) != meta["hash"]:
        raise ValueError(f"unexpected content for {key}")
    part = directory / (key + ".part")
    # Copy compressed video packets only. Never decode or save an audio track.
    with av.open(io.BytesIO(buf)) as source:
        video = source.streams.video[0]
        codec = video.codec_context.name
        if codec in {"h264", "hevc", "mpeg4", "av1"}:
            with av.open(str(part), "w", format="mp4") as target:
                stream = target.add_stream_from_template(video)
                for packet in source.demux(video):
                    if packet.dts is not None:
                        packet.stream = stream
                        target.mux(packet)
        else:
            # Some .mp4 records contain VP6 in FLV, incompatible with MP4 stream copy.
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    "pipe:0",
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "16",
                    "-fps_mode",
                    "passthrough",
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "mp4",
                    str(part),
                ],
                input=buf,
                check=True,
                timeout=120,
            )
            print("converted", key, codec, flush=True)
    with media.opened(part) as (cont, stream):
        if len(cont.streams) != 1:
            raise ValueError("expected only video")
        seconds = media.duration(stream)
        if seconds <= 0 or seconds > 600:
            raise ValueError("invalid media length")
    media.read_at(part, [seconds * 0.25, seconds * 0.75])
    data = {
        "video": key,
        **meta,
        "seconds": seconds,
        "silent_hash": digest(part.read_bytes()),
    }
    part.replace(file)
    receipt.write_text(json.dumps(data), encoding="utf8")
    return data


def dump_lines(path, rows):
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("manifest changed, select a fresh output directory")
    else:
        path.write_bytes(data)
    return digest(data)


def prepare(root, split, workers):
    folder = root / split
    folder.mkdir(parents=True, exist_ok=True)
    videos = folder / "videos"
    videos.mkdir(exist_ok=True)
    base, n = SPLITS[split]
    qa, _ = body(f"{RAW}/{base}.csv", 4 * 1024**2)
    temporal, _ = body(f"{RAW}/gsub_{base}.json", 4 * 1024**2)
    windows = json.loads(temporal)
    # Val sources 0:48 are reserved for development. Training uses disjoint
    # sources 48:288 with all their supervised windows, never the test videos.
    subset = selected(
        csv.DictReader(io.StringIO(qa.decode("utf-8-sig"))),
        n,
        skip=SPLITS["dev"][1] if split == "fit" else 0,
        per_source=None if split == "fit" else 3,
    )
    catalog = inventory()
    if subset.keys() - catalog.keys():
        raise ValueError(f"mirror missing {sorted(subset.keys() - catalog.keys())}")
    data = [annotation(r, windows[k]) for k, items in subset.items() for r in items]
    inputs, labels = zip(*data)
    if len({r["id"] for r in inputs}) != len(inputs):
        raise ValueError("repeated question id")
    for name in SPLITS.keys() - {split}:
        other = root / name / "inputs.jsonl"
        if other.exists() and {
            json.loads(line)["video"] for line in other.read_bytes().splitlines()
        } & set(subset):
            raise ValueError("source leakage")
    total = sum(catalog[k]["bytes"] for k in subset)
    print(split, "sources", n, "questions", len(data), "bytes", total, flush=True)
    if total > 2 * 1024**3:
        raise ValueError("sample over 2 GiB")
    hashes = {
        "inputs": dump_lines(folder / "inputs.jsonl", inputs),
        "labels": dump_lines(folder / "labels.jsonl", labels),
    }
    start = time.monotonic()

    def fetch(key):
        try:
            return fetch_video(videos, key, catalog[key])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            print("failed", key, type(exc).__name__, str(exc)[:100], flush=True)
            return None

    with ThreadPoolExecutor(workers) as pool:
        result = list(pool.map(fetch, subset))
    if any(row is None for row in result):
        raise RuntimeError("sample incomplete, rerun to resume. No substitution.")
    sources = dump_lines(folder / "sources.jsonl", result)
    if len({row["silent_hash"] for row in result}) != len(result):
        raise ValueError("duplicate media")
    for name in SPLITS.keys() - {split}:
        other = root / name / "sources.jsonl"
        if other.exists() and {
            json.loads(line)["hash"] for line in other.read_bytes().splitlines()
        } & {r["hash"] for r in result}:
            raise ValueError("raw media leakage")
    delta = max(
        abs(row["seconds"] - windows[row["video"]]["duration"]) for row in result
    )
    report = dict(
        seed=SEED,
        annotation_revision=ANNOTATION,
        mirror_revision=MIRROR,
        csv=digest(qa),
        temporal=digest(temporal),
        sources=sources,
        **hashes,
        n=n,
        questions=len(data),
        bytes=total,
        max_duration_delta=delta,
    )
    dump_lines(folder / "manifest.json", [report])
    print("ready", split, round(time.monotonic() - start, 1), "s", report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=list(SPLITS))
    parser.add_argument("--root", type=Path, default=Path("data/v2/next"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    prepare(**vars(parser.parse_args()))
