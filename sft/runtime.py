"""One shared instance. Adapter switching is process-local and serialized."""

import threading
import time
from contextlib import nullcontext
from functools import lru_cache

from .protocol import parse, validate

LOCK = threading.Lock()


@lru_cache(maxsize=1)
def assets():
    from .model import load_model

    return load_model()


def plan(mode, messages, record, obs=None):
    start = time.perf_counter()
    try:
        from .model import generate

        with LOCK:
            model, tok = assets()
            with model.disable_adapter() if mode == "base" else nullcontext():
                raw = generate(model, tok, [messages])[0]
        call = parse(raw)
        valid = validate(call, obs)
        reason = None if valid else "invalid_call"
    except (ImportError, OSError, RuntimeError, ValueError) as err:
        raw, valid, reason = "", False, type(err).__name__
    record(
        "planner",
        mode=mode,
        stage="inspect" if obs else "route",
        raw=raw,
        fallback=not valid,
        reason=reason,
        observation=obs,
        ms=round((time.perf_counter() - start) * 1000, 1),
    )
    return call if valid else None
