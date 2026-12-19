"""Video-only evidence. No access to questions, labels, filenames or benchmark categories."""

import base64
import itertools

import cv2
import numpy as np

from videoseek.features import encoder, unit
from videoseek.video import preprocess


def sample(path):
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if n < 2 or fps < 1:
            raise ValueError("短视频至少需要两帧")
        # Sample at most 40 frames to keep the full-video diagnostic bounded.
        ids = np.rint(np.linspace(0, n - 1, min(40, n))).astype(int)
        selected = np.rint(np.linspace(0, len(ids) - 1, 8)).astype(int)
        gray = []
        thumbs = {}
        last = -1
        for j, i in enumerate(ids):
            if i - last > 20:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            else:
                for _ in range(i - last - 1):
                    cap.grab()
            ok, frame = cap.read()
            if not ok:
                raise ValueError("读取视频失败")
            last = i
            small = cv2.resize(frame, (160, 96), interpolation=cv2.INTER_AREA)
            gray.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            if j in selected:
                thumbs[j] = frame
        return (
            [thumbs[j] for j in selected],
            np.stack(gray),
            ids[selected] / fps,
            n / fps,
        )
    finally:
        cap.release()


def motion(gray, duration):
    """Robust movement, divergence and temporal change in the image and its two halves."""
    y, x = np.mgrid[-1:1:96j, -1:1:160j].astype(np.float32)
    flow = np.stack(
        [
            cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 13, 3, 5, 1.2, 0)
            for a, b in itertools.pairwise(gray)
        ]
    )
    dx = flow[..., 0] / 160
    dy = flow[..., 1] / 96
    mag = np.hypot(dx, dy)
    change = np.abs(np.diff(gray.astype(np.float32), axis=0)) / 255

    def speed(field):
        a, b = np.maximum([field[:, :46].mean(), field[:, 50:].mean()], 1e-6)
        return float(np.clip(np.log(a / b), -3, 3))

    total = mag.mean() + 1e-6
    brightness = gray.astype(float).mean((1, 2)) / 255
    return np.array(
        [
            dx.mean() / total,
            dy.mean() / total,
            ((x * dx + y * dy).mean()) / total,
            (x * dy - y * dx).mean() / total,
            speed(mag),
            speed(change),
            np.log1p(100 * total * len(mag) / duration),
            np.log1p(20 * change.mean() * len(mag) / duration),
            brightness[-1] - brightness[0],
            np.max(change.mean((1, 2))) / (change.mean() + 1e-6),
        ],
        dtype=np.float32,
    )


def picture(frames):
    h, w = frames[0].shape[:2]
    scale = min(256 / w, 210 / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    tiles = [cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in frames]
    grid = np.vstack((np.hstack(tiles[:4]), np.hstack(tiles[4:])))
    ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("关键帧编码失败")
    return base64.b64encode(buf).decode()


def frame_vectors(frames):
    arr = np.stack([preprocess(frame) for frame in frames])
    return unit(encoder("vision").run(None, {"pixel_values": arr})[0])


def inspect(path):
    frames, gray, ts, duration = sample(path)
    vec = frame_vectors(frames)
    return vec, motion(gray, duration), ts, picture(frames)
