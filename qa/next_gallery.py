"""Measure first-stage transfer on a complete gallery, with and without option expansion."""

import argparse
import json
from pathlib import Path

from qa.next_index import Bank
from qa.next_infer import lines
from qa.next_score import hit, references
from qa.point_runtime import mix
from videoseek.choices import triplet
from videoseek.moments import make_pool
from videoseek.rerank import shortlist
from videoseek.retrieval import Engine


def retrieve(bank):
    engine = Engine(bank.jobs)
    library = bank.jobs.library()
    if set(library) != set(bank.mapping):
        raise ValueError("unexpected index entries")
    revision = tuple((key, engine.version(key)) for key in library)
    baseline = engine.local(revision)
    for query, vectors in zip(bank.rows, bank.vectors, strict=True):
        record = {}
        for variant, q in (("question", vectors[0]), ("expanded", mix(vectors))):
            old = shortlist(baseline, q, engine.matrix, 3)
            pool = make_pool(
                engine, library, revision, "local", query["question"], vector=q
            )
            hits = [
                {
                    "source": bank.mapping[h["id"]],
                    "span": h["span"],
                    "file": h["file_rank"],
                    "moment": h["moment_rank"],
                    "score": h.get("rank_score"),
                }
                for h in pool["hits"]
            ]
            record[variant] = {"v1": [bank.mapping[x[0][0]] for x in old], "hits": hits}
        yield {"id": query["id"], "variants": record}


def metrics(records, targets):
    results = {}
    for variant in ("question", "expanded"):
        vals = []
        for record, target in zip(records, targets, strict=True):
            if record["id"] != target["id"]:
                raise ValueError("question misalignment")
            value = record["variants"][variant]
            hits = value["hits"]
            files = [
                v["source"]
                for v in sorted(hits, key=lambda v: v["file"])
                if v["moment"] == 1
            ]
            gold = target["video"]
            row = {
                "v1_top1": value["v1"][0] == gold,
                "v1_top3": gold in value["v1"],
                "dual_top1": files[0] == gold,
                "dual_top3": gold in files,
                "joint_top1": hits[0]["source"] == gold,
            }
            for policy, pool in (
                ("same", sorted(hits, key=lambda h: (h["file"], h["moment"]))),
                ("switch", sorted(hits, key=lambda h: (h["moment"], h["file"]))),
                ("ranked", hits),
                ("all", hits),
            ):
                chosen = pool if policy == "all" else pool[:2]
                row[policy + "_source"] = any(h["source"] == gold for h in chosen)
                row[policy + "_point"] = any(
                    h["source"] == gold
                    and any(hit(t, target) for t in triplet(*h["span"]))
                    for h in chosen
                )
            vals.append(row)
        results[variant] = {k: sum(v[k] for v in vals) for k in vals[0]}
    return {
        "n": len(records),
        "sources": len({x["video"] for x in targets}),
        "metrics": results,
    }


def main(folder, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    bank = Bank(folder)
    with output.open("x", encoding="utf8") as f:
        for record in retrieve(bank):
            print(json.dumps(record), file=f, flush=True)
    # Evaluation only after all candidates have been persisted.
    results = metrics(lines(output), references(folder))
    with output.with_suffix(".metrics.json").open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2)
    print(results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    main(**vars(p.parse_args()))
