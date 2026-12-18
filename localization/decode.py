"""Score all contiguous spans. Clip indices use [start, end) throughout."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=96)
def candidates(n):
    return np.triu_indices(n + 1, 1)


def suppress(left, right, scores, k=5, threshold=0.5):
    result = []
    scores = scores.copy()
    for _ in range(k):
        j = scores.argmax()
        if not np.isfinite(scores[j]):
            break
        a, b = int(left[j]), int(right[j])
        result.append([a * 2, b * 2, float(scores[j])])
        shared = np.maximum(0, np.minimum(right, b) - np.maximum(left, a))
        scores[shared / (right - left + b - a - shared) > threshold] = -np.inf
    return result


def decode(seq, method, param, k=5):
    n = len(seq)
    if method == "fixed":
        # Score fixed windows by mean similarity, moving at a two-second stride.
        width = min(int(param), n)
        left = np.arange(n - width + 1)
        right = left + width
        prefix = np.r_[0, seq[:, 0].cumsum()]
        scores = (prefix[right] - prefix[left]) / width
    else:
        left, right = candidates(n)
        length = right - left
        if method == "adaptive":
            # Standardized, length-normalized evidence with a per-clip penalty.
            prefix = np.r_[0, (seq[:, 1] - param).cumsum()]
            scores = (prefix[right] - prefix[left]) / np.sqrt(length)
        else:
            prefix = np.r_[0, seq[:, 0].cumsum()]
            evidence = prefix[right] - prefix[left]
            if method == "region":
                scores = evidence / length**param
            else:
                boundary = seq[left, 1] + seq[right - 1, 2]
                scores = evidence / np.sqrt(length) + param * boundary
    return suppress(left, right, scores, k)


def iou(pred, windows):
    a, b = pred[:2]

    def overlap(c, d):
        common = max(0, min(b, d) - max(a, c))
        return common / (b - a + d - c - common)

    return max((overlap(c, d) for c, d in windows), default=0.0)


def score(preds, windows):
    vals = [iou(p, windows) for p in preds]
    return [int(vals[0] >= 0.5), int(vals[0] >= 0.7), vals[0], int(max(vals) >= 0.5)]
