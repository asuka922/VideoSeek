"""Presentation-time sampling shared by the local index and evidence reader."""

import base64
import math
from contextlib import contextmanager
from dataclasses import dataclass

import av
import cv2
import numpy as np

INDEX_VERSION = "clip-b32-pts-v2"


@dataclass(frozen=True)
class Frame:
    requested: float
    pts: float
    bgr: np.ndarray


@contextmanager
def opened(path):
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError("媒体中没有视频流")
            stream = container.streams.video[0]
            stream.thread_count = 2
            if not stream.time_base or stream.time_base <= 0:
                raise ValueError("无法确定视频时间基准")
            yield container, stream
    except av.error.FFmpegError as exc:
        raise ValueError("无法解码视频，请检查媒体文件") from exc


def duration(stream):
    if stream.duration and stream.duration > 0:
        return float(stream.duration * stream.time_base)
    if stream.container.duration and stream.container.duration > 0:
        return stream.container.duration / av.time_base
    raise ValueError("无法读取视频时长")


def seconds(frame, stream):
    # Subtract the start of this stream for files with a nonzero PTS origin.
    return float((frame.pts - (stream.start_time or 0)) * stream.time_base)


def frame_at(frame, stream, target):
    image = frame.to_ndarray(format="bgr24")
    rotation = getattr(frame, "rotation", 0)
    if rotation in (90, -90, 180, -180):
        image = np.ascontiguousarray(np.rot90(image, rotation // 90))
    return Frame(float(target), round(max(0.0, seconds(frame, stream)), 6), image)


def sample(container, stream, times):
    """Select the actual frame displayed at t, even if the preceding frame is held."""
    wanted = iter(times)
    target = next(wanted, None)
    if target is None:
        return
    previous = None
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        at = seconds(frame, stream)
        while at > target + 1e-6:
            if previous is None and at - target > 1.0:
                raise ValueError("画面时间轴存在间断")
            yield frame_at(previous if previous is not None else frame, stream, target)
            target = next(wanted, None)
            if target is None:
                return
        previous = frame
    if previous is None:
        raise ValueError("视频中没有可读取的画面")
    while target is not None:
        yield frame_at(previous, stream, target)
        target = next(wanted, None)


def read_at(path, times):
    """Bound random-access decoding to the relevant keyframes, retaining actual PTS."""
    if not times or any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("取帧时间无效")
    points = sorted(set(times))
    groups = []
    for t in points:
        if not groups or t - groups[-1][-1] > 4:
            groups.append([])
        groups[-1].append(t)
    found = {}
    with opened(path) as (container, stream):
        if points[-1] >= duration(stream) + 0.05:
            raise ValueError("取帧时间超出视频")
        for i, group in enumerate(groups):
            if i or group[0] > 4:
                pts = int(group[0] / stream.time_base) + (stream.start_time or 0)
                container.seek(pts, stream=stream, backward=True)
            for item in sample(container, stream, group):
                found[item.requested] = item
    return [found[t] for t in times]


class Timeline:
    """One small luminance comparison per index sample. No OCR or per-question lookahead."""

    def __init__(self):
        self.previous = None
        self.cuts = []
        self.count = 0

    def update(self, frame):
        thumb = cv2.cvtColor(
            cv2.resize(frame.bgr, (160, 96), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        if self.previous is not None:
            change = cv2.absdiff(thumb, self.previous)
            fraction = float((change > 14).mean())
            if fraction >= 0.004:
                self.cuts.append((round(frame.requested, 3), round(fraction, 4)))
        self.previous = thumb
        self.count += 1

    def info(self):
        # Keep metadata bounded on long moving footage, while preserving source order.
        sparse = sorted(sorted(self.cuts, key=lambda p: -p[1])[:512])
        return {
            "index_version": INDEX_VERSION,
            "samples": self.count,
            "change_ratio": round(len(self.cuts) / max(1, self.count - 1), 4),
            "changes": [t for t, _ in sparse],
        }


def jpeg_strip(frames, width=384, height=256):
    scaled = []
    for frame in frames:
        img = frame.bgr
        h, w = img.shape[:2]
        factor = min(width / w, height / h, 1.0)
        scaled.append(
            cv2.resize(
                img,
                (max(1, round(w * factor)), max(1, round(h * factor))),
                interpolation=cv2.INTER_AREA,
            )
        )
    # Unexpected resolution changes must not cause implicit cropping.
    h = max(im.shape[0] for im in scaled)
    strip = np.hstack(
        [
            cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT)
            for im in scaled
        ]
    )
    ok, buf = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("候选帧编码失败")
    return base64.b64encode(buf).decode("ascii"), int(strip.shape[0] * strip.shape[1])
