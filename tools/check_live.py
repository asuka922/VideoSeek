"""Compare both planners through the full public demo video pipeline."""

import json
from pathlib import Path

import requests

from .check_agent import BASE, KEY, QUESTIONS


def main():
    runs = []
    for question in (
        "Find: Chef makes pizza and cuts it up.",
        QUESTIONS[0],
        QUESTIONS[4],
        QUESTIONS[3],
    ):
        for mode in ("base", "sft"):
            res = requests.post(
                BASE + "/agent",
                json={"video_id": KEY, "query": question, "planner": mode},
                timeout=300,
            )
            res.raise_for_status()
            obj = res.json()
            calls = [s for s in obj["trace"] if s["tool"] == "planner"]
            refs = [
                e
                for s in obj["trace"]
                if s["tool"] == "inspect_frames"
                for e in s["evidence"]
            ]
            print(
                mode,
                question,
                obj["status"],
                obj["answer"],
                [s["fallback"] for s in calls],
                flush=True,
            )
            assert obj["planner"] == mode and len(refs) <= 5
            if question != QUESTIONS[3]:
                assert calls and all(
                    s["reason"] in (None, "invalid_call") for s in calls
                )
            if obj["status"] == "answered":
                assert obj["citation"] in refs and all(
                    x in refs for x in obj["citations"]
                )
            else:
                assert not obj["citations"]
            runs.append(obj)
            Path("results/sft/live.json").write_text(
                json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf8"
            )


if __name__ == "__main__":
    main()
