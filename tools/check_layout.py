"""Verify field binding is independent of the reading order of the same development OCR boxes."""

import argparse
import copy
import json
import random
from pathlib import Path

from tools.check_evidence import lines
from tools.screen_score import checked, score, summarize
from videoseek import choices, verification
from videoseek.evidence import create


def unavailable(*_, **__):
    raise AssertionError("the OCR-only replay must not access a model")


def reorder(records, mode):
    rand = random.Random(2026)
    for view in records:
        for boxes in view["ocr"]:
            if mode == "reversed":
                boxes.reverse()
            elif mode == "shuffled":
                rand.shuffle(boxes)
            elif mode == "sidebar":
                # A visually distant column is interleaved in the text stream.
                boxes[:] = [
                    word
                    for item in boxes
                    for word in (
                        item,
                        {
                            "text": "返回列表",
                            "confidence": 0.99,
                            "bbox": [1800, item["bbox"][1], 1900, item["bbox"][3]],
                        },
                    )
                ]
    return records


def replay(archive, mode):
    old = archive["response"]
    if old["request"]["screen_reader"] != "ocr" or old["request"]["early_stop"]:
        raise ValueError("use a fixed-budget OCR run")
    state = create(old["request"])
    state.update(
        sources=old["sources"],
        choice=old["choice"],
        screen=True,
        goal=choices.goal(old["question"]),
        evidence=reorder(copy.deepcopy(old["evidence"]), mode),
    )
    verification.verify(state, unavailable)
    if state["usage"]["visual_calls"] or state["usage"]["text_calls"]:
        raise ValueError("unexpected model call")
    return {**archive, "response": state, "ms": 0}


def run(folder, archive, output):
    if folder.name not in {"dev", "pilot"}:
        raise ValueError("use development data only")
    refs = lines(folder / "questions.jsonl")
    checked(refs, archive)
    predictions = {v["id"]: v for v in lines(archive)}
    data = {}
    for mode in ("original", "reversed", "shuffled", "sidebar"):
        pairs = []
        identical = 0
        for q in refs:
            if q["kind"] in ("missing", "clarify"):
                continue
            row = predictions[q["id"]]
            obj = replay(row, mode)
            pairs.append(score(q, obj))
            identical += obj["response"]["facts"] == row["response"]["facts"]
        data[mode] = {**summarize(pairs)["direct"], "identical_facts": identical}
        print(mode, data[mode])
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf8") as file:
        json.dump(data, file, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "archive", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
