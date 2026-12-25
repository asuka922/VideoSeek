"""Features shared by training and serving. No dataset attributes or correct answers."""

import re

import numpy as np

from videoseek.features import encode_text, tokenizer

LOG_FLOOR = -12.0
LOG_SCALE = 5.0


def log_feature(logprob):
    return min(0.0, max(LOG_FLOOR, logprob)) / LOG_SCALE


NAMES = [
    "first_logit",
    "first_vote",
    "second_logit",
    "second_vote",
    "clip_avg",
    "clip_peak",
    "clip_question_option",
    "clip_early_late",
    "clip_order",
    "simultaneous",
    "change_cut",
    "horizontal",
    "vertical",
    "zoom",
    "rotation",
    "brightness",
    "relative_flow",
    "relative_diff",
    "relative_same_flow",
    "relative_same_diff",
    "global_flow",
    "global_diff",
    "normal_speed",
    "equal_speed",
]


def split_event(text):
    s = re.split(
        r"\s*(?:,\s*then\b|\band then\b|\bfollowed by\b|\bbefore\b|\bafter which\b|\bthen\b)\s*",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    return s if len(s) == 2 and all(s) else (text, text)


def phrases(q, opts):
    result = [q]
    for o in opts:
        result.extend([o, q + " " + o, *split_event(o)])
    return result


def encode_phrases(texts):
    # CLIP has a 77-token context, including the two boundary tokens.
    def clip(s):
        ids = tokenizer().encode(s).ids
        if len(ids) > 77:
            return tokenizer().decode(ids[1:76])
        return s

    ordered = sorted(set(texts), key=lambda x: (len(x), x))
    out = {}
    for j in range(0, len(ordered), 32):
        chunk = ordered[j : j + 32]
        vecs = encode_text([clip(s) for s in chunk])
        out.update(zip(chunk, vecs, strict=True))
    return out


def direction(s, pos, neg):
    return float(bool(re.search(pos, s))) - float(bool(re.search(neg, s)))


def make(q, opts, vec, flow, first, second, vectors):
    """An answer option is scored independently of its letter, then centered within its question."""
    lower = q.lower()
    when = direction(lower, r"first|begin|earlier|start", r"second|last|later|end of")
    dx, dy, zoom, rotation, rel, diff, global_flow, global_diff, brightness, cut = map(
        float, flow
    )
    upper = bool(
        re.search(
            r"\b(above|upper|top|below|bottom|lower)\b",
            (q + " " + " ".join(opts)).lower(),
        )
    )
    direction_of_comparison = (
        -1
        if re.search(r"^.*?\b(below|bottom|lower)\b", lower)
        and not re.search(r"\b(above|top|upper)\b.*\b(below|bottom|lower)\b", lower)
        else 1
    )
    result = []
    for i, option in enumerate(opts):
        o = option.lower()
        s = vec @ vectors[option]
        l, r = split_event(option)
        early = vec[:4].mean(0)
        late = vec[4:].mean(0)
        order = float((early - late) @ (vectors[l] - vectors[r]))
        simultaneous = float(
            bool(re.search(r"same time|simultaneous|together|concurrently", o))
        )
        horizontal = direction(
            o,
            r"to (the )?right|rightward|towards? (the )?right",
            r"to (the )?left|leftward|towards? (the )?left",
        )
        vertical = direction(
            o,
            r"downward|to (the )?bottom|moving down|going down|falling",
            r"upward|to (the )?top|moving up|going up|rising",
        )
        radial = direction(
            o,
            r"zoom\w* in|towards? (the )?camera|closer|expand|larger|bigger|approach|grow",
            r"zoom\w* out|away from|furth|farth|contract|smaller|shrink|reced",
        )
        spin = direction(o, r"\bclockwise\b", r"anticlockwise|counter.?clockwise")
        bright = direction(o, r"bright|lighter", r"dark|dimmer")
        speed = direction(
            o,
            r"fast|quick|rapid|accelerat|time.lapse|greater|higher|high speed",
            r"slow|decelerat|lesser|lower|low speed",
        )
        same = float(bool(re.search(r"same|equal|identical", o)))
        normal = float(bool(re.search(r"normal|real.time|regular speed", o)))
        sign = direction_of_comparison if upper else 0
        g = 0 if upper else speed
        result.append(
            [
                log_feature(first["logits"][i]),
                int(first["pick"] == i),
                log_feature(second["logits"][i]),
                int(second["pick"] == i),
                s.mean() * 40,
                s.max() * 40,
                float(vec.mean(0) @ vectors[q + " " + option]) * 40,
                (s[:4].mean() - s[4:].mean()) * when * 45,
                order * 30,
                simultaneous,
                simultaneous * min(4, cut / 3),
                horizontal * dx * 4,
                vertical * dy * 4,
                radial * zoom * 5,
                spin * rotation * 5,
                bright * brightness * 4,
                sign * speed * rel,
                sign * speed * diff,
                same * abs(rel) * upper,
                same * abs(diff) * upper,
                g * (global_flow - 2),
                g * (global_diff - 2),
                normal,
                same * upper,
            ]
        )
    x = np.asarray(result, dtype=np.float64)
    assert x.shape == (len(opts), len(NAMES)) and np.isfinite(x).all()
    return x - x.mean(0)
