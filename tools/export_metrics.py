"""Export only selected numeric aggregates, without questions, media IDs or paths."""

import argparse
import json
import math
from pathlib import Path


def load(name):
    return json.loads((Path("results") / name).read_bytes())


def select(row, *keys):
    return {key: row[key] for key in keys}


def check_numeric(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            check_numeric(value)
    elif isinstance(obj, list):
        for value in obj:
            check_numeric(value)
    elif type(obj) not in (int, float) or (
        isinstance(obj, float) and not math.isfinite(obj)
    ):
        raise ValueError("Only numeric metrics can be exported")


def screen_row(report):
    row = {
        **select(report, "groups", "n", "over_budget"),
        "direct": select(
            report["direct"],
            "n",
            "answered",
            "covered",
            "supported",
            "abstained",
            "error",
        ),
        "missing": select(report["by_kind"]["missing"], "n", "abstained", "error"),
        "ambiguous": select(
            report["by_kind"]["clarify"], "n", "clarified", "no_look", "error"
        ),
        "cost": select(
            report["cost"], "frames", "visual_calls", "text_calls", "ocr_frames"
        ),
    }
    if "ocr_cache_hits" in report["cost"]:
        row["cost"]["ocr_cache_hits"] = report["cost"]["ocr_cache_hits"]
    if "binding" in report:
        row["other_id"] = {
            k: report["binding"][k]["other_id"] for k in ("direct", "missing")
        }
    return row


def pair_delta(record):
    return select(
        record,
        "n",
        "improved",
        "regressed",
        "delta_pp",
        "cluster_ci95_pp",
        "same_first",
        "second_changed",
    )


def screen_results():
    def row(split, key):
        return screen_row(load(f"v2/screens/{split}/{key}.metrics.json"))

    def gallery(name):
        report = load(f"v2/screens/report/{name}.json")
        return {
            "videos": report["index"]["size"],
            **{
                k: select(report["metrics"][k], "n", "both", "exact", "ready")
                for k in ("clip", "hybrid")
            },
        }

    def chain(name, static, adaptive):
        report = load(f"v2/chains/{name}.json")
        return {
            "static": screen_row(report["methods"][static]),
            "adaptive": screen_row(report["methods"][adaptive]),
            "paired": pair_delta(report["against"][adaptive][static]),
        }

    dev = chain("dev/paired-with-old", "staticText1", "activeText1")
    dev["previous"] = screen_row(
        load("v2/chains/dev/paired-with-old.json")["methods"]["old6"]
    )
    return {
        "single_dev": {k: row("dev", k) for k in ("early3", "noCache", "cache")},
        "single_frozen": {
            k: row("report", k)
            for k in ("uniform6", "static6", "adaptive6", "deployed")
        },
        "multi_dev": dev,
        "multi_frozen": chain("report/pair", "static6", "adaptive6"),
        "clarification_candidates": {
            "full": gallery("gallery"),
            "masked_title": gallery("masked"),
        },
        "after_layout_fix_regression_only": {
            "single": row("report", "repaired"),
            "multi": screen_row(
                load("v2/chains/report/post-repair.json")["methods"]["repaired"]
            ),
        },
    }


def paired_natural(record):
    return select(record, "n", "groups", "improved", "regressed", "delta_pp", "ci95")


def reading(folder, name, methods):
    # Costs refer to reader calls. Replaying an attribution method never calls the VLM.
    predictions = load(f"{folder}/{name}.metrics.json")
    prefix = "direct" if name == "direct" else "gallery"
    records = load(f"{folder}/{prefix}_evidence.json")
    comparisons = load(f"{folder}/{prefix}_evidence.comparisons.json")
    result = select(predictions, "questions", "sources", "actual_calls")
    result["methods"] = {}
    for method in methods:
        item = records[method]
        reference = predictions["policies"][method]
        fields = (
            "n",
            "source",
            "source_answer",
            "coverage",
            "cited",
            "joint",
            "invalid",
            "incomplete",
        )
        if select(reference, *fields) != select(item["policies"]["reader"], *fields):
            raise ValueError(f"reader replay mismatch for {method}")
        row = select(
            reference,
            "n",
            "source",
            "source_answer",
            "coverage",
            "invalid",
            "incomplete",
        )
        row["cost"] = select(
            reference["cost"],
            "frames",
            "visual_calls",
            "prompt_tokens",
            "completion_tokens",
            "pixels",
        )
        for tag in ("reader", "expanded", "trained"):
            attributed = item["policies"][tag]
            if any(
                attributed[k] != reference[k]
                for k in ("n", "source", "source_answer", "coverage")
            ):
                raise ValueError(
                    "attribution changed a prediction or the observed frames"
                )
            row[tag] = select(attributed, "cited", "joint")
        result["methods"][method] = row
    result["point6_trained_minus_reader"] = paired_natural(
        records["point6"]["comparisons"]["reader_trained"]["joint"]
    )
    result["same_trained_attribution"] = {
        f"point6_minus_{base}": paired_natural(
            comparisons[base + "_point6"]["trained"]["joint"]
        )
        for base in methods
        if base != "point6"
    }
    return result


def natural_results():
    root = "v2/next/report"
    grid = load(root + "/grid.metrics.json")
    gallery = load(root + "/gallery.metrics.json")
    keys = ["middle", "question", "expanded", "reversed"]
    keys.extend(
        f"{model}_{seed}"
        for model in ("linear", "frame", "temporal", "position", "visual")
        for seed in (42, 123, 2026)
    )
    return {
        "grid_top1": {
            **select(grid, "n", "groups"),
            "hits": select(grid["top1"], *keys),
        },
        "retrieval": {
            **select(gallery, "n", "sources"),
            **{
                k: select(gallery["metrics"][k], "dual_top1", "dual_top3")
                for k in ("question", "expanded")
            },
        },
        "known_video": reading(root, "direct", ("uniform6", "clip6", "point6")),
        "gallery_top1": reading(root, "gallery_read", ("uniform6", "point6")),
    }


def collect():
    temporal = load("report.json")["mean"]
    retrieval = load("evidence/catalog.json")
    sft = load("sft/report.json")
    sft["four_shot"] = load("sft/fewshot.json")["metrics"]
    qa = load("qa/report.json")["all"]
    gallery = load("qa/gallery.json")
    live = load("qa/live-policy.json")
    out = {
        "qvhighlights": {
            **select(retrieval, "videos", "queries"),
            "temporal_pct": {
                name: select(temporal[name], "R1@0.5", "R1@0.7", "mIoU")
                for name in ("adaptive", "region", "joint")
            },
            "retrieval_hits": {
                key: {
                    mode: retrieval["metrics"][key][mode]["hits"]
                    for mode in ("before", "after")
                }
                for key in ("video@1", "joint@1")
            },
        },
        "tool_replay": {
            name: {
                metric: select(sft[name][metric], "hits", "n")
                for metric in ("route", "first_call", "two_step")
            }
            for name in ("base", "four_shot", "sft")
        },
        "tempcompass_project_split": {
            "known_video": {
                name: select(qa[name], "hits", "total")
                for name in ("base", "dense", "combined", "selected")
            },
            "selected_minus_base": select(
                qa["against"]["base"],
                "delta_pp",
                "cluster_ci95_pp",
                "improved",
                "regressed",
            ),
            "gallery": select(
                gallery,
                "questions",
                "videos",
                "video_before_r1",
                "video_after_r1",
                "joint_original",
                "joint_base",
                "joint_selected",
            ),
            "known_video_http": {
                mode: select(
                    live[mode],
                    "questions",
                    "correct",
                    "total_calls",
                    "p50_ms",
                    "p95_ms",
                )
                for mode in ("always", "risk")
            },
        },
    }
    if Path("results/v2/moments-http.json").is_file():
        moment = load("v2/selector.json")
        live_moment = load("v2/moments-http.json")
        out["qvhighlights"]["budgeted_moments"] = {
            **select(moment, "n", "sources", "recall", "historical"),
            "same_pool": {
                key: select(moment["controls"][key], "hits", "two", "fixed_first")
                for key in ("switch", "same", "normalized", "no_prior", "selected")
            },
            "http": live_moment,
        }
    if Path("results/v2/pairs.json").is_file():
        out["tempcompass_project_split"]["answer_flipped_pairs"] = select(
            load("v2/pairs.json"),
            "questions",
            "inputs",
            "ambiguous_inputs",
            "ambiguous_questions",
            "deterministic_top1_ceiling",
            "pairs",
            "groups",
            "base",
            "selected",
            "delta_pp",
            "cluster_ci95_pp",
            "improved",
            "regressed",
        )
    if Path("results/v2/screens/report/repaired.metrics.json").is_file():
        out["synthetic_screens"] = screen_results()
    if Path("results/v2/next/report/gallery_evidence.json").is_file():
        out["next_gqa_project_split"] = natural_results()
    check_numeric(out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("benchmarks/summary.json"))
    p.add_argument(
        "--check",
        action="store_true",
        help="compare with local reports without writing",
    )
    args = p.parse_args()
    summary = collect()
    target = args.output
    if args.check:
        if json.loads(target.read_bytes()) != summary:
            p.error("published metrics differ from local reports")
    else:
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(
            (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode()
        )
    print("verified" if args.check else "wrote", target)
