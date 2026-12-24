"""One-pass choice reader and time attribution, shared by the offline protocol and local API."""

import time

from localization import point
from qa import grounded
from videoseek.choices import time_plan
from videoseek.evidence import StaleSource, fingerprint
from videoseek.features import encode_text, tokenizer
from videoseek.local_vlm import vlm
from videoseek.moments import make_pool
from videoseek.retrieval import Busy
from videoseek.video_agent import SLOTS


def bounded(text):
    parts = text.split()
    while parts and len(tokenizer().encode(" ".join(parts)).ids) > 77:
        parts.pop()
    if not parts:
        raise ValueError("query does not fit CLIP")
    return " ".join(parts)


def variants(question, options):
    return [bounded(q) for q in [question, *[question + " " + v for v in options]]]


def mix(vectors):
    from videoseek.features import unit

    # The ordered options are user-visible, the correct option is never supplied.
    return unit(vectors[0] + vectors[1:].mean(axis=0))


def schedule(policy, seconds, score, budget):
    if budget not in (3, 6):
        raise ValueError("expected a three- or six-frame budget")
    if policy == "uniform":
        return sorted(
            t
            for i in range(budget // 3)
            for t in time_plan({"duration": seconds}, "uniform", i, budget, [], "")[0]
        )
    if policy not in ("clip", "point"):
        raise ValueError("unknown frame selection policy")
    times = point.propose(score, seconds)
    if budget == 6:
        times += point.propose(score, seconds, seen=times)
    return sorted(times)


def read(
    call,
    record,
    matrix,
    vectors,
    question,
    options,
    policy,
    budget,
    net=None,
    attribute="reader",
):
    # Missing trained weights have an explicit zero-shot fallback.
    actual = "clip" if policy == "point" and net is None else policy
    x = point.signals(matrix, vectors, question, record["seconds"])
    scores = point.scores(net if actual == "point" else None, x)
    times = schedule(actual, record["seconds"], scores, budget)
    answer = grounded.direct(call, record["file"], question, options, times)
    answer.update(sampler=actual, attribution="reader")
    if attribute not in ("reader", "point", "clip"):
        raise ValueError("unknown attribution mode")
    if attribute != "reader" and answer["choice"]:
        learned = net if attribute == "point" else None
        answer["reader_cite"] = answer["cite"]
        answer["cite"] = point.evidence(
            point.scores(learned, x), record["seconds"], answer["frames"]
        )
        answer["frame"] = str(answer["frames"].index(answer["cite"]) + 1)
        answer["attribution"] = "point" if learned is not None else "clip"
    return answer


def live_call(system, query, fields, images, limit):
    start = time.perf_counter()
    result, usage = vlm.ask(system, query, fields, images, limit)
    cost = {
        "ms": round(1000 * (time.perf_counter() - start), 2),
        "visual_calls": 1,
        "text_calls": 0,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }
    return result, cost


def run(engine, source, question, options, policy, budget, attribute="reader"):
    if not SLOTS.acquire(blocking=False):
        raise Busy()
    try:
        toc = time.perf_counter()
        vectors = encode_text(variants(question, options))
        candidates = []
        if source == "library":
            library = engine.jobs.library()
            if not library:
                raise ValueError("没有可用视频")
            revision = tuple((k, engine.version(k)) for k in library)
            pool = make_pool(
                engine, library, revision, "local", question, vector=mix(vectors)
            )
            candidates = [
                r["id"]
                for r in sorted(pool["hits"], key=lambda r: r["file_rank"])
                if r["moment_rank"] == 1
            ]
            source = candidates[0]
        row = engine.jobs.entry(source)
        if not row:
            raise KeyError(source)
        revision = fingerprint(engine, source)
        record = {"file": row["file"], "seconds": row["duration"]}
        use_model = "point" in (policy, attribute)
        net = (
            point.restore(point.WEIGHT)
            if use_model and point.WEIGHT.is_file()
            else None
        )
        answer = read(
            live_call,
            record,
            engine.matrix(source),
            vectors,
            question,
            options,
            policy,
            budget,
            net,
            attribute,
        )
        if not answer["choice"] or answer["cite"] not in answer["frames"]:
            raise ValueError("模型未给出完整的选项和帧引用")
        if fingerprint(engine, source) != revision:
            raise StaleSource("视频已更新，请重新提问")
        return {
            "video_id": source,
            "video_name": row["name"],
            "version": revision,
            "candidates": candidates,
            "answer": options["ABCDE".index(answer["choice"])],
            "budget": budget,
            "policy": policy,
            "fallback": "point_missing" if use_model and net is None else None,
            "ms": round(1000 * (time.perf_counter() - toc), 1),
            **answer,
        }
    finally:
        SLOTS.release()
