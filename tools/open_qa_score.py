"""Seal action diagnostics and prepare blind review. Semantic scoring requires prior human labels."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import cv2

from tools.open_qa_eval import (
    ACTIVE_METHODS,
    METHODS,
    frame_hash,
    read_rows,
    request,
    write_json,
)
from videoseek import media
from videoseek.assets import sha

OTHERS = METHODS[1:]
FIELDS = (
    "visual_calls",
    "text_calls",
    "planner_calls",
    "frames",
    "pixels",
    "prompt_tokens",
    "completion_tokens",
    "ms",
    "model_ms",
    "planner_ms",
    "decode_ms",
)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def unique(rows, *fields):
    data = {}
    for item in rows:
        key = item[fields[0]] if len(fields) == 1 else tuple(item[k] for k in fields)
        if key in data:
            raise ValueError(f"duplicate key {key}")
        data[key] = item
    return data


def load_run(path):
    meta = json.loads((path / "run.json").read_bytes())
    files = (
        "manifest.json",
        "predictions.jsonl",
        "steps.jsonl",
        "costs.jsonl",
        "failures.jsonl",
    )
    if any(sha(path / f) != meta["files"][f] for f in files):
        raise ValueError("run files changed after inference")
    manifest = json.loads((path / "manifest.json").read_bytes())
    questions = unique(manifest["questions"], "qid")
    for row in questions.values():
        # Question normalizes whitespace before the controller sees it.
        row["query"] = request(row).query
    roster = tuple(manifest["methods"])
    if manifest["qids"] != list(questions) or roster not in (METHODS, ACTIVE_METHODS):
        raise ValueError("invalid roster or method order")
    expected = {(q, m) for q in questions for m in roster}
    pred, steps, costs, failures = [
        unique(read_rows(path / f), "qid", "method") for f in files[1:]
    ]
    for data in (pred, steps, costs, failures):
        if not data.keys() <= expected:
            raise ValueError("unknown prediction")
    for q, m in sorted(expected):
        k = q, m
        row = questions[q]
        if k not in pred:
            err = failures.get(k, {}).get("error", "missing prediction")
            pred[k] = {
                **row,
                "method": m,
                "status": "failed",
                "answer": "",
                "facts": [],
                "error": err,
            }
        p = pred[k]
        if p["video_id"] != row["video_id"] or p["query"] != row["query"]:
            raise ValueError("question or source changed")
        if p["status"] not in {"answered", "abstained", "failed"}:
            raise ValueError("unknown prediction status")
        if p["status"] != "failed" and (
            k not in steps or k not in costs or k in failures
        ):
            raise ValueError("incomplete execution evidence")
    return manifest, pred, steps, costs


def action_pair(a, f):
    left, right = a["state"], f["state"]
    shared = bool(a["first_hash"] and a["first_hash"] == f["first_hash"])
    pair = {
        "first_equal": shared,
        "natural": left.get("screen") is False,
        "entered_second": any(e["fixed_second"] for e in f["events"]),
        "need": left["evidence"][0]["need"] if left["evidence"] else None,
        "early_stop": len(left["evidence"]) == 1
        and any(x["tool"] == "early_stop" for x in left["trace"]),
        "valid_pair": False,
    }
    if not pair["entered_second"]:
        return pair
    if (
        not shared
        or left["evidence"][:1] != right["evidence"][:1]
        or a["pre_hash"] != f["pre_hash"]
    ):
        raise ValueError("unmatched first look")
    actions = [
        [e["action"] for e in s["trace"] if e["tool"] == "inspect_frames"]
        for s in (left, right)
    ]
    if any(len(s["evidence"]) != 2 for s in (left, right)):
        return pair
    x, y = left["evidence"][1], right["evidence"][1]
    if x["video_id"] != y["video_id"] or x["revision"] != y["revision"]:
        raise ValueError("unmatched source")
    a_pts, f_pts = x["frames"], y["frames"]
    images = [[v["sha256"] for v in t["decoded"][1]] for t in (a, f)]
    pairs = list(zip(a["calls"], f["calls"]))
    identical_input_drift = [
        i
        for i, (p, q) in enumerate(pairs)
        if p["input_hash"] == q["input_hash"] and p.get("response") != q.get("response")
    ]
    pair.update(
        valid_pair=True,
        action_a=actions[0][1],
        action_f=actions[1][1],
        action_changed=actions[0][1] != actions[1][1],
        request_changed=x["requested"] != y["requested"],
        pts_sequence_changed=a_pts != f_pts,
        pts_set_changed=set(a_pts) != set(f_pts),
        image_set_changed=set(images[0]) != set(images[1]),
        all_pts_set_changed=set(left["evidence"][0]["frames"] + a_pts)
        != set(right["evidence"][0]["frames"] + f_pts),
        same_input_drift=identical_input_drift,
        response_changed=(left["status"], left["answer"], left["facts"])
        != (right["status"], right["answer"], right["facts"]),
    )
    return pair


def diagnostics(manifest, pred, steps, costs):
    qids = manifest["qids"]
    by_q = {}
    for q in qids:
        if (q, "A") not in steps or (q, "F") not in steps:
            by_q[q] = {"missing": True}
            continue
        a = steps[q, "A"]
        pair = action_pair(a, steps[q, "F"])
        s = a["state"]
        pair.update(
            planner=s["effective_planner"],
            fallback=s["fallback"],
            candidates=len(s["candidates"]),
            localizer=s.get("localizer"),
            ranker=s.get("ranker"),
        )
        if (q, "Bplus") in steps:
            if a["pre_hash"] != steps[q, "Bplus"]["pre_hash"]:
                raise ValueError("B+ used different retrieval state")
            pair["plus_fill"] = (steps[q, "Bplus"]["direct_plan"] or {}).get("fill")
        by_q[q] = pair
    fields = (
        "first_equal",
        "natural",
        "entered_second",
        "early_stop",
        "valid_pair",
        "action_changed",
        "request_changed",
        "pts_sequence_changed",
        "pts_set_changed",
        "image_set_changed",
        "all_pts_set_changed",
        "same_input_drift",
        "response_changed",
        "missing",
    )
    totals = {k: sum(bool(x.get(k)) for x in by_q.values()) for k in fields}
    methods = {}
    roster = tuple(manifest.get("methods", METHODS))
    for m in roster:
        records = [costs[q, m] for q in qids if (q, m) in costs]
        methods[m] = {
            "counts": dict(Counter(pred[q, m]["status"] for q in qids)),
            "cost_rows": len(records),
            "unique_pts_sum": sum(r["unique_pts"] for r in records),
            "unique_images_sum": sum(r["unique_images"] for r in records),
            "planner_tokens": {
                field: sum(item[field] for r in records for item in r["planner_tokens"])
                for field in ("prompt_tokens", "completion_tokens")
            },
            **{
                mode: {k: round(sum(r[mode][k] for r in records), 3) for k in FIELDS}
                for mode in ("logical", "incremental")
            },
        }
    extra = {}
    if roster == ACTIVE_METHODS:
        pairs = {}
        for q in qids:
            if any((q, k) not in steps for k in ("A", "G", "K")):
                pairs[q] = {"missing": True}
                continue
            if steps[q, "A"]["pre_hash"] != steps[q, "G"]["pre_hash"]:
                raise ValueError("G used a different retrieval state")
            pairs[q] = action_pair(steps[q, "G"], steps[q, "K"])
        extra["active_questions"] = pairs
        extra["active_counts"] = {
            k: sum(bool(x.get(k)) for x in pairs.values()) for k in fields
        }
    return {
        **extra,
        "n": len(qids),
        "semantic_score": None,
        "methods": methods,
        "action_counts": totals,
        "questions": by_q,
    }


def pair_table(qids, baseline, pred, costs, success=None, *, primary="A"):
    rows = []
    for q in qids:
        keys = [(q, m) for m in (primary, baseline)]
        result = None
        if success is not None:
            result = {
                (True, True): "both",
                (True, False): f"only_{primary}",
                (False, True): "only_other",
                (False, False): "neither",
            }[tuple(success[k] for k in keys)]
        rows.append(
            {
                "qid": q,
                "pair": result,
                "group_source": pred[keys[0]]["video_id"],
                "status": {k[1]: pred[k]["status"] for k in keys},
                "costs": {k[1]: costs.get(k, {}).get("logical") for k in keys},
            }
        )
    summary = None
    if success is not None:
        count = Counter(row["pair"] for row in rows)
        summary = {
            k: count[k] for k in ("both", f"only_{primary}", "only_other", "neither")
        }
        summary[f"{primary}_minus_other"] = (
            count[f"only_{primary}"] - count["only_other"]
        )
    return {"other": baseline, "n": len(qids), "summary": summary, "rows": rows}


def mapping(qids, seed, methods=METHODS):
    keys = [(q, m) for q in qids for m in methods]
    random.Random(seed).shuffle(keys)
    return [
        {"id": f"R{i:04d}", "qid": q, "method": m} for i, (q, m) in enumerate(keys, 1)
    ]


def cited_frame(home, pred, ref):
    path = home / "uploads" / (pred["video_id"] + ".mp4")
    item = media.read_at(path, [ref["requested"]])[0]
    if item.pts != ref["pts"] or frame_hash(item) != ref["sha256"]:
        raise ValueError("cannot reproduce cited frame")
    return item.bgr


def blind(path, output, seed):
    manifest, pred, steps, costs = load_run(path)
    run_id = sha(path / "run.json")
    home = Path(manifest["home"])
    output.mkdir(parents=True, exist_ok=False)
    private, packet = output / "private", output / "blind"
    private.mkdir()
    packet.mkdir()
    roster = tuple(manifest["methods"])
    refs = mapping(manifest["qids"], seed, roster)
    write_rows(private / "mapping.jsonl", refs)
    write_json(private / "diagnostics.json", diagnostics(manifest, pred, steps, costs))
    for m in roster[1:]:
        write_json(
            private / f"A_{m}.json", pair_table(manifest["qids"], m, pred, costs)
        )
    if roster == ACTIVE_METHODS:
        write_json(
            private / "G_K.json",
            pair_table(manifest["qids"], "K", pred, costs, primary="G"),
        )
    cards, template, seen = [], [], set()
    lines = [
        "# 引用复核",
        "",
        "请按原帧判断全部必要事实。题面预设、相邻帧与常识均不能代替引用。",
        "",
    ]
    if not manifest["approved_sha256"]:
        lines.extend(["本批缺少预测前人工核准，材料仅供复盘，不能形成正式得分。", ""])
    for entry in refs:
        key = entry["qid"], entry["method"]
        p, rid = pred[key], entry["id"]
        status = p["status"]
        text = {"abstained": "拒答", "failed": "无有效输出"}.get(status, p["answer"])
        card = {
            "id": rid,
            "qid": entry["qid"],
            "query": p["query"],
            "response": text,
            "facts": [],
        }
        lines.extend([f"## {rid} · {entry['qid']}", "", "    " + p["query"], ""])
        # Use indented literal text. A model response must never become active Markdown.
        lines.extend(["    " + part for part in text.splitlines()] + [""])
        for i, ref in enumerate(p["facts"], 1):
            if p["video_id"] not in seen:
                if sha(home / "uploads" / (p["video_id"] + ".mp4")) != p["video_id"]:
                    raise ValueError("source changed after run")
                seen.add(p["video_id"])
            bgr = cited_frame(home, p, ref)
            name = f"{rid}-{i}.png"
            ok, buf = cv2.imencode(".png", bgr)
            if not ok:
                raise ValueError("frame encoding failed")
            with (packet / name).open("xb") as f:
                f.write(buf.tobytes())
            card["facts"].append(
                {"text": ref["text"], "pts": ref["pts"], "image": name}
            )
            lines.extend(["    " + part for part in ref["text"].splitlines()])
            lines.extend(["", f"![证据 {i} · {ref['pts']:.6f} 秒]({name})", ""])
        cards.append(card)
        template.append(
            {
                "id": rid,
                "run_sha256": run_id,
                "reviewer": "",
                "all_correct": None,
                "supported": None,
                "unsupported_claim": None,
                "proper_refusal": None,
                "reason": "",
                "disputed": False,
                "resolution": "",
            }
        )
    write_rows(packet / "cards.jsonl", cards)
    write_rows(packet / "ratings.template.jsonl", template)
    with (packet / "review.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines))
    write_json(
        private / "packet.json",
        {
            "manifest": sha(path / "manifest.json"),
            "run_sha256": run_id,
            "seed": seed,
            "files": {p.name: sha(p) for p in packet.iterdir()},
        },
    )


def adjudicate(manifest, pred, costs, labels, ratings, seed):
    gold = unique(labels, "qid")
    qids = manifest["qids"]
    if set(gold) != set(qids):
        raise ValueError("gold must cover the complete frozen roster")
    for q, g in gold.items():
        if (
            g.get("approval") != "approved"
            or not str(g.get("reviewer") or "").strip()
            or g.get("video_id") != pred[q, "A"]["video_id"]
            or not g.get("group")
            or type(g.get("answerable")) is not bool
            or not g.get("reason")
            or type(g.get("ordered")) is not bool
            or not g.get("subject")
        ):
            raise ValueError("unapproved, incomplete or mismatched gold")
        if g["answerable"] and (not g.get("facts") or not g.get("intervals")):
            raise ValueError("missing answer evidence")
    pos = [q for q in qids if gold[q]["answerable"]]
    neg = [q for q in qids if not gold[q]["answerable"]]
    if not pos or not neg:
        raise ValueError("both answerable and missing-evidence questions are required")
    reviews = unique(ratings, "id")
    roster = tuple(manifest.get("methods", METHODS))
    if roster not in (METHODS, ACTIVE_METHODS):
        raise ValueError("unrecognized comparison")
    refs = mapping(qids, seed, roster)
    if set(reviews) != {item["id"] for item in refs}:
        raise ValueError("incomplete blind review")
    verdicts, success = [], {}
    for item in refs:
        q, m = item["qid"], item["method"]
        p, mark = pred[q, m], reviews[item["id"]]
        if {"qid", "method"} & mark.keys():
            raise ValueError("ratings must use anonymous IDs only")
        if (
            not mark["reviewer"].strip()
            or not mark["reason"].strip()
            or type(mark["disputed"]) is not bool
            or (mark["disputed"] and not mark["resolution"].strip())
        ):
            raise ValueError("missing reviewer, rationale or dispute resolution")
        answered = p["status"] == "answered"
        refused = p["status"] == "abstained"
        positive = gold[q]["answerable"]
        for field in (
            "all_correct",
            "supported",
            "unsupported_claim",
            "proper_refusal",
        ):
            if type(mark[field]) is not bool:
                raise ValueError("unrated outcome")
        if (
            (mark["proper_refusal"] and (positive or not refused))
            or (
                (mark["all_correct"] or mark["supported"] or mark["unsupported_claim"])
                and not answered
            )
            or (mark["unsupported_claim"] and mark["supported"])
        ):
            raise ValueError("rating conflicts with actual response")
        enough_refs = len(p["facts"]) >= (2 if gold[q]["ordered"] else 1)
        success[q, m] = bool(
            positive
            and answered
            and enough_refs
            and mark["all_correct"]
            and mark["supported"]
        )
        verdicts.append(
            {
                **item,
                **mark,
                "answerable": positive,
                "status": p["status"],
                "success": success[q, m],
                "group": gold[q]["group"],
            }
        )
    totals = {}
    for m in roster:
        missing = [r for r in verdicts if r["method"] == m and not r["answerable"]]
        totals[m] = {
            "success": sum(success[q, m] for q in pos),
            "answerable": len(pos),
            "missing": len(neg),
            "unsupported": sum(x["unsupported_claim"] for x in missing),
            "refused": sum(x["proper_refusal"] for x in missing),
            "failed": sum(pred[q, m]["status"] == "failed" for q in qids),
            "logical_ms": round(sum(costs[q, m]["logical"]["ms"] for q in qids), 2)
            if all((q, m) in costs for q in qids)
            else None,
        }
    simple = None
    if all(totals[m]["logical_ms"] is not None for m in ("B", "Bplus")):
        simple = min(
            ("B", "Bplus"),
            key=lambda m: (
                totals[m]["unsupported"],
                -totals[m]["success"],
                totals[m]["logical_ms"],
            ),
        )
    extra = {}
    if roster == ACTIVE_METHODS:
        extra["active_pairs"] = {
            m: pair_table(pos, m, pred, costs, success, primary="G")
            for m in ("A", "B", "Bplus", "K")
        }
    return {
        **extra,
        "methods": totals,
        "simple": simple,
        "reviewers": sorted({v["reviewer"] for v in verdicts}),
        "groups": dict(Counter(gold[q]["group"] for q in pos)),
        "pairs": {m: pair_table(pos, m, pred, costs, success) for m in OTHERS},
    }, verdicts


def score(path, gold, ratings, output, seed):
    manifest, pred, _, costs = load_run(path)
    if not manifest["approved_sha256"] or sha(gold) != manifest["approved_sha256"]:
        raise ValueError(
            "no matching pre-inference human approval; keep this run unscored"
        )
    marks = read_rows(ratings)
    run_id = sha(path / "run.json")
    if any(mark.get("run_sha256") != run_id for mark in marks):
        raise ValueError("ratings do not belong to this run")
    summary, verdicts = adjudicate(manifest, pred, costs, read_rows(gold), marks, seed)
    summary.update(
        run_sha256=run_id, gold_sha256=sha(gold), ratings_sha256=sha(ratings), seed=seed
    )
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "adjudication.jsonl", verdicts)
    write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("blind", "score"):
        sub = commands.add_parser(name)
        sub.add_argument("--pred", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--seed", type=int, choices=[2026], default=2026)
        if name == "score":
            sub.add_argument("--gold", type=Path, required=True)
            sub.add_argument("--ratings", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "blind":
        blind(args.pred, args.output, args.seed)
    else:
        score(args.pred, args.gold, args.ratings, args.output, args.seed)


if __name__ == "__main__":
    main()
