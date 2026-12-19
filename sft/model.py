import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .protocol import prompt_ids

BASE = "models/planner-base"
ADAPTER = "models/tool-lora"
DATA = Path("data/trajectories")
RESULT = Path("results/sft")


def read(split):
    buf = (DATA / f"{split}.jsonl").read_bytes()
    assert (
        hashlib.sha256(buf).hexdigest()
        == json.loads((DATA / "manifest.json").read_text())[split]["sha256"]
    )
    return [json.loads(s) for s in buf.splitlines()]


def load_model(with_adapter=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dt = (
        torch.bfloat16
        if device == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    tok = AutoTokenizer.from_pretrained(
        BASE, local_files_only=True, padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, dtype=dt, attn_implementation="sdpa"
    ).to(device)
    if with_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=False)
    return model.eval(), tok


@torch.inference_mode()
def generate(model, tok, batch):
    examples = [{"input_ids": prompt_ids(tok, m)} for m in batch]
    x = tok.pad(examples, padding=True, return_tensors="pt").to(model.device)
    ids = model.generate(
        **x,
        max_new_tokens=96,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
    )
    return tok.batch_decode(ids[:, x.input_ids.shape[1] :], skip_special_tokens=True)
