"""Evaluate endpoint-identical choice inference without feeding any answer or interval label to it."""

import argparse
import json
import time
from pathlib import Path

from localization import point
from qa.next_index import Bank
from qa.next_infer import Responses, lines, load_inputs
from qa.point_runtime import read
from videoseek.local_vlm import vlm


def gallery_map(path, variant):
    # Source selection consumes only ranked predictions, without joining a reference file.
    choices = {}
    for row in lines(path):
        hits = row["variants"][variant]["hits"]
        first = [v for v in hits if v["file"] == 1 and v["moment"] == 1]
        if row["id"] in choices or len(first) != 1:
            raise ValueError("expected a unique rank-one file for every gallery query")
        choices[row["id"]] = first[0]["source"]
    return choices


def run(
    folder,
    output,
    policies,
    weights=None,
    gallery=None,
    variant="expanded",
    attribute="reader",
):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata, _ = load_inputs(folder)
    bank = Bank(folder)
    net = point.restore(weights) if weights else None
    if (
        any(p.startswith("point") for p in policies) or attribute == "point"
    ) and net is None:
        raise ValueError("point evaluation requires a frozen checkpoint")
    call = Responses(folder / "responses")
    selected = gallery_map(gallery, variant) if gallery else None
    if selected is not None and (
        selected.keys() != {v["id"] for v in bank.rows}
        or set(selected.values()) - metadata.keys()
    ):
        raise ValueError("gallery does not match this split")
    start = time.monotonic()
    with output.open("x", encoding="utf8") as out:
        for i, (r, text) in enumerate(zip(bank.rows, bank.vectors, strict=True), 1):
            source = selected[r["id"]] if selected is not None else r["video"]
            record = {
                "seconds": metadata[source]["seconds"],
                "file": folder / "videos" / (source + ".mp4"),
            }
            outputs = {}
            for key in policies:
                outputs[key] = [
                    read(
                        call,
                        record,
                        bank.features[source],
                        text,
                        r["question"],
                        r["options"],
                        key[:-1],
                        int(key[-1]),
                        net,
                        attribute,
                    )
                ]
            print(
                json.dumps({"id": r["id"], "source": source, "outputs": outputs}),
                file=out,
                flush=True,
            )
            if i == 1 or i % 20 == 0 or i == len(bank.rows):
                print(
                    i,
                    "of",
                    len(bank.rows),
                    "actual",
                    call.physical,
                    "cache",
                    call.hits,
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    vlm.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=[
            f"{method}{n}" for method in ("clip", "uniform", "point") for n in (3, 6)
        ],
        default=["uniform6", "clip6", "point6"],
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--gallery", type=Path)
    parser.add_argument(
        "--variant", choices=["question", "expanded"], default="expanded"
    )
    parser.add_argument(
        "--attribute", choices=["reader", "point", "clip"], default="reader"
    )
    run(**vars(parser.parse_args()))
