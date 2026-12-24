"""Compare general visual retrieval and OCR-prefiltered candidates in the whole screen library."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

from tools.screen_eval import index
from videoseek import screen
from videoseek.evidence import create
from videoseek.retrieval import Engine
from videoseek.review import Controller


def observe(engine, question, ocr):
    start = time.perf_counter()
    state = create(
        {"video_id": "library", "query": question, "ocr": ocr, "mode": "screen"}
    )
    controller = Controller(engine)
    controller.step(state)
    controller.step(state)
    assert not state["usage"]["frames"]
    return {
        "ids": [v["id"] for v in state["sources"]],
        "pause": state["status"] == "needs_input",
        "ms": round((time.perf_counter() - start) * 1000, 2),
    }


def measure(rows, questions):
    n = len(rows)
    counts = {
        "n": n,
        "any": 0,
        "both": 0,
        "exact": 0,
        "target": 0,
        "paused": 0,
        "ready": 0,
    }
    for pred, q in zip(rows, questions, strict=True):
        ids = set(pred["ids"])
        pair = set(q["pair"])
        counts["any"] += bool(ids & pair)
        counts["both"] += pair <= ids
        counts["exact"] += ids == pair
        counts["target"] += q["source"] in ids
        counts["paused"] += pred.get("pause", False)
        counts["ready"] += pred.get("pause", False) and pair <= ids
    counts["median_ms"] = median(v["ms"] for v in rows)
    return counts


def run(folder, output, mask_title=False):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    questions = [
        json.loads(line)
        for line in (folder / "questions.jsonl").read_bytes().splitlines()
    ]
    # Four unique phrasings per source. "clarify" and "missing" repeat the result question.
    questions = [q for q in questions if q["kind"] not in ("clarify", "missing")]
    if mask_title:
        # A separate ablation removes the task name from user input. For the result
        # queries this intentionally leaves identical wording and an ambiguous source.
        from tools.screen_fixture import scripts

        titles = list(scripts(folder.name))
        for q in questions:
            title = titles[int(q["group"][-2:])]["title"]
            if title not in q["question"]:
                raise ValueError("unexpected fixture")
            q["question"] = q["question"].replace(title, "本次操作")
    start = time.perf_counter()
    jobs = index(folder, folder / "home-gallery")
    library = jobs.library()
    entry = {
        "size": len(library),
        "setup_ms": round((time.perf_counter() - start) * 1000),
        **{
            k: sum(v.get(k, 0) for v in library.values())
            for k in ("index_ocr_frames", "index_ocr_pixels", "index_ocr_ms")
        },
        "terms": sum(len(v.get("text_terms", [])) for v in library.values()),
    }
    engine = Engine(jobs)
    data = {}
    metrics = {}
    for name in ("clip", "ocr", "hybrid"):
        rows = []
        for row in questions:
            query = row["question"]
            if name == "ocr":
                start = time.perf_counter()
                ids = screen.shortlist(library, query)
                result = {
                    "ids": ids,
                    "ms": round((time.perf_counter() - start) * 1000, 2),
                }
            else:
                result = observe(engine, query, name == "hybrid")
            rows.append({"id": row["id"], **result})
        data[name] = rows
        metrics[name] = measure(rows, questions)
    by_kind = {}
    for kind in sorted({row["kind"] for row in questions}):
        keep = [i for i, q in enumerate(questions) if q["kind"] == kind]
        by_kind[kind] = {
            k: measure([v[i] for i in keep], [questions[i] for i in keep])
            for k, v in data.items()
        }
    report = {
        "index": entry,
        "mask_title": mask_title,
        "by_kind": by_kind,
        "metrics": metrics,
        "predictions": data,
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(entry, metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mask-title", action="store_true")
    run(**vars(p.parse_args()))
