"""Known-source, sparse-evidence multiple-choice reader. No answer keys or timestamps as inputs."""

from videoseek import choices, media
from videoseek.video_agent import TEXT, enum

FIRST = """These are three chronological video frames, left (1), middle (2), right (3).
Note the most relevant visible action in at most 16 English words, without inferring invisible details.
Pick the best answer, then cite the frame most directly showing the event in question. If uncertain, give your best estimate.
For a second look, would you need to see what happened just before that frame (earlier), just after (later),
around it (nearby), or in other parts of the video because the event is absent (elsewhere)?"""
SECOND = """Select the best answer using previous visual evidence and three new frames in the same video.
Cite the strongest direct evidence for the event in the question. Use P for the previous observation
or 1, 2, 3 for the left, middle, right new frame. Use the times to determine event order.
If unsure, make the most plausible choice."""
PRIOR = "Select the most plausible answer to this question without seeing the video."
DIRECTIONS = ("earlier", "later", "nearby", "elsewhere")
CONCISE = FIRST.replace(
    "Note the most relevant visible action in at most 16 English words, without inferring invisible details.\n",
    "",
)
REVISE = SECOND.replace(
    "previous visual evidence", "a tentative guess based on earlier frames"
).replace(
    "previous observation",
    "previously selected frame (only if you agree with the earlier answer)",
)


def prompt(question, options):
    if not 2 <= len(options) <= 5:
        raise ValueError("expected two to five options")
    letters = "ABCDE"[: len(options)]
    return question + "\n" + "\n".join(
        f"{a}. {b}" for a, b in zip(letters, options, strict=True)
    ), enum(letters)


def follow_up(seconds, first, policy):
    """The same three survey frames for all policies. Only the policy sees the gap."""
    entry = {"duration": seconds}
    standard = choices.time_plan(entry, "uniform", 1, 6, [], "")[0]
    if policy == "uniform" or first.get("cite") is None:
        return standard, "uniform"
    if policy != "active":
        raise ValueError("unknown follow-up policy")
    direction = first["need"]
    if direction == "elsewhere":
        return standard, "uniform"
    # A local search around the actual cited frame. Fall back to global exploration
    # at a boundary. No interval annotations or answer text are used.
    at = first["cite"]
    step = min(3.0, seconds / 12)
    shifts = {"earlier": [-3, -2, -1], "later": [1, 2, 3], "nearby": [-1, 1, 2]}[
        direction
    ]
    points = []
    for t in [at + i * step for i in shifts] + standard:
        if 0 <= t < seconds and all(
            abs(t - v) > 0.1 * step for v in points + first["frames"]
        ):
            points.append(t)
        if len(points) == 3:
            return sorted(points), direction
    return standard, "uniform"


def survey(seconds):
    return choices.time_plan({"duration": seconds}, "uniform", 0, 6, [], "")[0]


def prior(call, question, options):
    query, letters = prompt(question, options)
    result, cost = call(PRIOR, query, {"choice": letters}, [], 24)
    return {"choice": result.get("choice"), "frames": [], "cite": None, "usage": cost}


def inspect(call, path, question, options, times, previous=None, *, reader="concise"):
    query, letters = prompt(question, options)
    items = media.read_at(path, times)
    image, pixels = media.jpeg_strip(items)
    frames = [v.pts for v in items]
    images = [
        (
            "Frames 1, 2, 3 at times in seconds: "
            + ", ".join(f"{t:.2f}" for t in frames),
            image,
        )
    ]
    if previous is None:
        fields = {
            "observation": TEXT,
            "choice": letters,
            "frame": enum("123"),
            "need": enum(DIRECTIONS),
        }
        if reader == "concise":
            del fields["observation"]
            result, cost = call(CONCISE, query, fields, images, 48)
        else:
            result, cost = call(FIRST, query, fields, images, 100)
    else:
        refs = "123"
        if previous["cite"] is not None:
            refs = "P123"
            if reader == "concise":
                query += f"\nPrior prediction at {previous['cite']:.2f}s (P): option {previous['choice']}. Revise if appropriate."
            else:
                query += f"\nPrevious observation (P) at {previous['cite']:.2f}s: {previous['observation']}"
        result, cost = call(
            REVISE if reader == "concise" else SECOND,
            query,
            {"choice": letters, "frame": enum(refs)},
            images,
            48,
        )
    ref = result.get("frame")
    cite = None
    if ref:
        cite = previous["cite"] if ref == "P" else frames[int(ref) - 1]
    return {
        "choice": result.get("choice"),
        "frame": ref,
        "cite": cite,
        "frames": frames,
        "reader": reader,
        "observation": result.get("observation", "")[:220],
        "need": result.get("need", "elsewhere"),
        "requested": times,
        "usage": {**cost, "pixels": pixels},
    }


ONCE = """Answer the visual question using the chronological frames. Each image strip contains
three frames in order from left to right. Choose the best option letter and the number
of the frame most directly showing the queried event. If uncertain, give your best estimate."""


def direct(call, path, question, options, times):
    """Read all selected evidence in one call, preserving the same three-frame strip resolution."""
    if len(times) not in (3, 6) or times != sorted(times):
        raise ValueError("expected three or six ordered frames")
    query, letters = prompt(question, options)
    items = media.read_at(path, times)
    frames = [f.pts for f in items]
    pixels = 0
    images = []
    for i in range(0, len(times), 3):
        picture, size = media.jpeg_strip(items[i : i + 3])
        pixels += size
        caption = f"Frames {i + 1}, {i + 2}, {i + 3} at times in seconds: " + ", ".join(
            f"{t:.2f}" for t in frames[i : i + 3]
        )
        images.append((caption, picture))
    fields = {"choice": letters, "frame": enum("123456"[: len(items)])}
    result, cost = call(ONCE, query, fields, images, 64)
    ref = result.get("frame")
    return {
        "choice": result.get("choice"),
        "frame": ref,
        "cite": None if ref is None else frames[int(ref) - 1],
        "frames": frames,
        "requested": times,
        "reader": "direct",
        "usage": {**cost, "pixels": pixels},
    }
