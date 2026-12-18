"""Read just the video features from the public Moment-DETR tar.gz.

The default fast path uses HTTP ranges. A regular full tar.gz is also accepted.
Never extract arbitrary paths or load pickled arrays from the archive.
"""

import io
import json
import re
import sys
import tarfile
import zlib
from pathlib import Path

import numpy as np

from tools.ranges import STEP, TOTAL, download

START = 7230000000
ROOT = Path("data/chunks")


def sync(block):
    # Locate a dynamic DEFLATE block, allowing an arbitrary bit offset.
    # A 32 KiB placeholder history is flushed well before the CLIP files.
    prefix = int.from_bytes(block[:1048576], "little")
    for shift in range(8):
        buf = (prefix >> shift).to_bytes(1048576, "little")
        for j, y in enumerate(buf[:65536]):
            if y & 7 != 4:
                continue
            d = zlib.decompressobj(-15, zdict=bytes(32768))
            try:
                decoded = d.decompress(buf[j:])
            except zlib.error:
                continue
            if len(decoded) > 65000 and b"features/slowfast_features/" in decoded:
                return shift, j
    raise ValueError("Unknown gzip layout. Supply the original full archive instead.")


def stream():
    first = (ROOT / str(START)).read_bytes()
    shift, offset = sync(first)
    d = zlib.decompressobj(-15, zdict=bytes(32768))
    carry = b""
    for a in range(START, TOTAL, STEP):
        block = carry + (ROOT / str(a)).read_bytes()
        carry = block[-1:]
        if shift:
            buf = np.frombuffer(block, np.uint8)
            block = ((buf[:-1] >> shift) | (buf[1:] << (8 - shift))).tobytes()
        else:
            block = block[:-1]
        yield d.decompress(block[offset:])
        offset = 0
    if not d.eof:
        raise ValueError("Truncated gzip")


def partial_files():
    buf = b""
    skip = 0
    for block in stream():
        buf += block
        if not skip:
            match = re.search(rb"features/clip_features/[a-zA-Z0-9_.-]+\x00", buf)
            if not match:
                buf = buf[-512:]
                continue
            buf = buf[match.start() :]
            skip = 1
        pos = 0
        while len(buf) - pos >= 512:
            if not any(buf[pos : pos + 512]):
                return
            info = tarfile.TarInfo.frombuf(buf[pos : pos + 512], "utf-8", "strict")
            end = pos + 512 + info.size
            padded = (end + 511) // 512 * 512
            if padded > len(buf):
                break
            yield info.name, buf[pos + 512 : end]
            pos = padded
        buf = buf[pos:]


def full_files(path):
    with tarfile.open(path, "r|gz") as archive:
        for info in archive:
            if (
                info.isfile()
                and info.name.startswith("features/clip_features/")
                and info.size < 2_000_000
            ):
                yield info.name, archive.extractfile(info).read()


def pack(files):
    needed = {
        json.loads(row)["vid"]
        for split in ("train", "val")
        for row in Path(f"data/{split}.jsonl").read_text(encoding="utf-8").splitlines()
    }
    vectors = {}
    for name, raw in files:
        vid = Path(name).stem
        if vid not in needed:
            continue
        with np.load(io.BytesIO(raw), allow_pickle=False) as entry:
            arr = entry["features"]
            if arr.ndim != 2 or arr.shape[1] != 512 or not np.isfinite(arr).all():
                raise ValueError((name, arr.shape))
            vectors[vid] = arr.astype(np.float16)
    missing = needed - vectors.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} videos: {list(missing)[:3]}")
    print(len(vectors), "complete videos", next(iter(vectors.values())).shape)
    np.savez("data/video.npz", **vectors)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        pack(full_files(sys.argv[1]))
    else:
        download(START)
        pack(partial_files())
