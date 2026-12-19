"""Shared contract for SFT, raw greedy replay and the online controller."""

import json
import re

SYSTEM = """You plan tools for visual video QA. Respond with one JSON object only.
For a specific visible event use {"name":"search","arguments":{"query":"event description"}}. Copy the event verbatim in the user's language, removing any wrapper like 'Find: '.
For a whole-video summary use {"name":"overview","arguments":{}}.
For sound, speech or external facts use {"name":"unsupported","arguments":{}}.
After a search result use {"name":"inspect_frames","arguments":{"ids":["start-end"]}}. Copy the first review_k IDs from ranked_ids in order. No explanation."""


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def action(name, **kwargs):
    return {"name": name, "arguments": kwargs}


def first(question):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]


def observation(spans, k):
    return {"ranked_ids": [f"{a:g}-{b:g}" for a, b, *_ in spans], "review_k": k}


def follow(messages, call, obs):
    return [
        *messages,
        {"role": "assistant", "content": encode(call)},
        {"role": "tool", "content": encode(obs)},
    ]


def expected(obs):
    return action("inspect_frames", ids=obs["ranked_ids"][: obs["review_k"]])


def parse(raw):
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("duplicate")
        return d

    try:
        obj = json.loads(raw, object_pairs_hook=unique)
        if isinstance(obj, dict):
            return obj
    except (ValueError, RecursionError):
        pass
    return None


def validate(obj, obs=None):
    if obs is not None:
        return obj == expected(obs)
    if obj in [action("overview"), action("unsupported")]:
        return True
    if not isinstance(obj, dict) or not isinstance(obj.get("arguments"), dict):
        return False
    q = obj["arguments"].get("query")
    return (
        isinstance(q, str)
        and 0 < len(q.strip()) <= 160
        and not re.search(r"<\||[\x00-\x1f]", q)
        and obj == action("search", query=q)
    )


def decisions(row):
    messages = first(row["question"])
    yield messages, row["target"]
    if "observation" in row:
        obs = row["observation"]
        yield follow(messages, row["target"], obs), expected(obs)


def prompt_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True
    )
