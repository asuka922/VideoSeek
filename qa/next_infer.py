"""Run a paired sparse frame benchmark. Does not open temporal annotations or labels."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from qa import grounded
from videoseek.assets import sha
from videoseek.local_vlm import vlm

POLICIES = ("text", "survey", "uniform", "active")


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class Responses:
    """Cache only byte-identical prompts, schemas and images under the same model files."""

    def __init__(self, folder):
        folder.mkdir(exist_ok=True, parents=True)
        self.folder = folder
        self.physical = 0
        self.hits = 0
        self.identity = [
            sha(p)
            for p in [
                Path("videoseek/local_vlm.py"),
                Path("models/runner/llama-server.exe"),
                Path("models/runner/mtmd.dll"),
                *sorted(Path("models/qwen").glob("*.gguf")),
            ]
        ]

    def __call__(self, system, query, fields, images, limit):
        key = hashlib.sha256(
            json.dumps([self.identity, system, query, fields, images, limit]).encode()
        ).hexdigest()
        path = self.folder / (key + ".json")
        cached = path.exists()
        if cached:
            result, cost = json.loads(path.read_bytes())
            self.hits += 1
        else:
            tic = time.perf_counter()
            result, usage = vlm.ask(system, query, fields, images, limit)
            self.physical += 1
            cost = {
                "ms": round((time.perf_counter() - tic) * 1000, 2),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "visual_calls": int(bool(images)),
                "text_calls": int(not images),
            }
            tmp = path.with_suffix(".part")
            tmp.write_bytes(json.dumps([result, cost]).encode())
            tmp.replace(path)
        return result, {**cost, "request": key, "disk_reuse": int(cached)}


def run_one(call, folder, record, question, options, policies, reader):
    path = folder / "videos" / (record["video"] + ".mp4")
    seconds = record["seconds"]
    output = {}
    if "text" in policies:
        output["text"] = [grounded.prior(call, question, options)]
    if set(policies) - {"text"}:
        first = grounded.inspect(
            call, path, question, options, grounded.survey(seconds), reader=reader
        )
        if "survey" in policies:
            output["survey"] = [first]
        for p in policies:
            if p in ("text", "survey"):
                continue
            times, action = grounded.follow_up(seconds, first, p)
            last = grounded.inspect(
                call, path, question, options, times, first, reader=reader
            )
            output[p] = [first, {**last, "action": action}]
    return output


def load_inputs(folder):
    signature = json.loads((folder / "manifest.json").read_bytes())
    for key in ("sources", "inputs"):
        if sha(folder / (key + ".jsonl")) != signature[key]:
            raise ValueError("inconsistent input manifest")
    sources = {r["video"]: r for r in lines(folder / "sources.jsonl")}
    for k, src in sources.items():
        if (
            not k.isdigit()
            or sha(folder / "videos" / (k + ".mp4")) != src["silent_hash"]
        ):
            raise ValueError("media changed")
    data = lines(folder / "inputs.jsonl")
    if any(
        set(r) != {"video", "id", "question", "options"} or r["video"] not in sources
        for r in data
    ):
        raise ValueError("inference accepts only user-visible inputs")
    return sources, data


def run(folder, output, policies, limit=None, reader="concise"):
    sources, rows = load_inputs(folder)
    if limit:
        rows = rows[:limit]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    call = Responses(folder / "responses")
    tic = time.perf_counter()
    with output.open("x", encoding="utf8") as f:
        for i, row in enumerate(rows, 1):
            result = run_one(
                call,
                folder,
                sources[row["video"]],
                row["question"],
                row["options"],
                policies,
                reader,
            )
            record = {"id": row["id"], "source": row["video"], "outputs": result}
            print(json.dumps(record, ensure_ascii=False), file=f, flush=True)
            if i % 10 == 0 or i == 1 or i == len(rows):
                print(
                    i,
                    len(rows),
                    "actual",
                    call.physical,
                    "cache",
                    call.hits,
                    "elapsed",
                    round(time.perf_counter() - tic, 1),
                    flush=True,
                )
    vlm.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    p.add_argument(
        "--limit", type=int, help="developer smoke test, not a full benchmark"
    )
    p.add_argument("--reader", choices=("concise", "caption"), default="concise")
    run(**vars(p.parse_args()))
