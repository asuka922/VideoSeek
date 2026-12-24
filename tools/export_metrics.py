"""Export only selected numeric aggregates, without questions, media IDs or paths."""

import json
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
    elif type(obj) not in (int, float):
        raise ValueError("Only numeric metrics can be exported")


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
    check_numeric(out)
    return out


if __name__ == "__main__":
    summary = collect()
    target = Path("benchmarks/summary.json")
    target.parent.mkdir(exist_ok=True)
    target.write_bytes((json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
    print(target)
