"""Constrained multiple-choice readout for actual VideoSeek frames. No answer key accepted."""

import time

import cv2
import requests

from videoseek.local_vlm import ModelUnavailable, vlm
from videoseek.video_agent import strip_image

SYSTEM = "Answer the visual multiple choice question. Frames are chronological, left to right. Select the most accurate answer. Output ONLY one option letter."


def frame_strip(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) <= 0:
            raise ValueError("invalid video")
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    return strip_image(path, 0, duration)


def predict(picture, q, opts, system=SYSTEM):
    letters = "ABCD"[: len(opts)]
    prompt = (
        q
        + "\n"
        + "\n".join(f"{ch}. {opt}" for ch, opt in zip(letters, opts, strict=True))
        + "\nAnswer:"
    )
    payload = {
        "model": "videoseek",
        "temperature": 0,
        "seed": 42,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
        "grammar": "root ::= [" + letters + "]",
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + picture},
                    },
                    {"type": "text", "text": prompt},
                ],
            },
        ],
    }
    with vlm.lock:
        vlm.ready()
        tic = time.perf_counter()
        try:
            res = vlm.session.post(
                vlm.base + "/v1/chat/completions", json=payload, timeout=(3, 90)
            )
            res.raise_for_status()
            out = res.json()
            choice = out["choices"][0]
            items = choice["logprobs"]["content"][0]["top_logprobs"]
            lp = {x["token"]: max(-20.0, x["logprob"]) for x in items}
            answer = letters.index(choice["message"]["content"].strip())
            logits = [lp.get(ch, -20.0) for ch in letters]
            if not any(v > -20 for v in logits):
                raise ValueError("No option logits")
            return {
                "pick": answer,
                "logits": logits,
                "ms": round((time.perf_counter() - tic) * 1000),
                "prompt_tokens": out["usage"]["prompt_tokens"],
            }
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            raise ModelUnavailable(f"Failed to score options: {e}") from e
