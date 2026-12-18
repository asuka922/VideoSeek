"""Feature engineering, independent of annotations. One row per two-second clip."""

import numpy as np

from videoseek.features import records, unit

NAMES = (
    "cos",
    "relative",
    "gap",
    "dispersion",
    "cut_left",
    "cut_right",
    "support",
    "near_left",
    "near_right",
    "far_left",
    "far_right",
    "visual_vote",
    "first",
    "last",
)


def signals(video, query):
    n = len(video)
    sim = np.einsum("ij,j->i", video, query)
    z = (sim - sim.mean()) / max(sim.std(), 0.01)
    affinity = video @ video.T
    cut = (1 - np.diag(affinity, 1)) * 5
    i = np.arange(n)
    # Non-local, visually similar clips can reinforce a noisy text-frame match.
    weights = np.exp((affinity - 1) * 12)
    vote = (weights * z).sum(1) / weights.sum(1)

    def distance(k):
        return 5 * (1 - affinity[i, (i + k).clip(0, n - 1)])

    return np.stack(
        [
            (sim - 0.24) * 20,
            z,
            (sim - sim.max()) * 20,
            np.full(n, sim.std() * 30),
            np.r_[0, cut],
            np.r_[cut, 0],
            (affinity.mean(1) - 0.65) * 5,
            distance(-3),
            distance(3),
            distance(-10),
            distance(10),
            vote,
            i == 0,
            i == n - 1,
        ],
        axis=1,
    ).astype("f")


def build():
    rows = records("train") + records("val")
    with np.load("data/text.npz") as t:
        queries = dict(zip(t["ids"], t["vectors"]))
    assert len(queries) == len(rows)
    x = np.zeros((len(rows), 75, len(NAMES)), np.float32)
    mask = np.zeros(x.shape[:2], bool)
    target = np.zeros((*x.shape[:2], 3), np.float32)
    with np.load("data/video.npz") as bank:
        for j, r in enumerate(rows):
            video = unit(bank[r["vid"]])
            n = len(video)
            assert 0 <= r["duration"] - 2 * n <= 2
            x[j, :n] = signals(video, queries[r["qid"]])
            mask[j, :n] = True
            for a, b in r["relevant_windows"]:
                assert a % 2 == b % 2 == 0 and 0 <= a < b <= 150
                target[j, a // 2 : b // 2, 0] = 1
                target[j, a // 2, 1] = 1
                target[j, b // 2 - 1, 2] = 1
    np.savez("data/signals.npz", x=x, mask=mask, y=target, ids=[r["qid"] for r in rows])
    print(
        x.shape,
        "missing tail:",
        (~mask).sum() - sum(75 - r["duration"] // 2 for r in rows),
    )


if __name__ == "__main__":
    build()
