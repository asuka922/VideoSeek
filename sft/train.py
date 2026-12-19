"""Teacher-forced, assistant-only cross entropy. Only project supervised tokens."""

import json
import math
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup

from .model import ADAPTER, DATA, RESULT, load_model, read
from .protocol import decisions, encode, prompt_ids


def samples(tok, split):
    for row in read(split):
        for messages, target in decisions(row):
            prefix = prompt_ids(tok, messages)
            out = tok.encode(encode(target), add_special_tokens=False) + [
                tok.eos_token_id
            ]
            assert len(out) <= 96
            yield prefix + out, [-100] * len(prefix) + out


def loss(model, tok, batch):
    length = max(len(x) for x, _ in batch)

    def tensor(i, pad):
        return torch.tensor(
            [b[i] + [pad] * (length - len(b[i])) for b in batch], device=model.device
        )

    ids = tensor(0, tok.pad_token_id)
    labels = tensor(1, -100)[:, 1:]
    base = model.get_base_model()
    hidden = base.model(
        input_ids=ids, attention_mask=ids.ne(tok.pad_token_id).long(), use_cache=False
    ).last_hidden_state
    keep = labels != -100
    logits = base.lm_head(hidden[:, :-1][keep])
    return F.cross_entropy(logits.float(), labels[keep]), len(logits)


def main():
    torch.set_num_threads(4)
    seed = 42
    torch.manual_seed(seed)
    rng = random.Random(seed)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), (
        "Requires a BF16 CUDA GPU"
    )
    base, tok = load_model(False)
    model = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    train = list(samples(tok, "train"))
    dev = list(samples(tok, "dev"))
    batch = 8
    epochs = 3
    lr = 0.0003
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps = math.ceil(len(train) / batch) * epochs
    sched = get_cosine_schedule_with_warmup(opt, 12, steps)
    info = {
        "seed": seed,
        "batch": batch,
        "epochs": epochs,
        "lr": lr,
        "steps": steps,
        "device": torch.cuda.get_device_name(),
        "params": model.get_nb_trainable_parameters(),
        "dtype": "bf16",
        "history": [],
        "manifest": json.loads((DATA / "manifest.json").read_text()),
    }
    print(info, flush=True)
    RESULT.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    best = math.inf
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(train)
        train_nll = tokens = 0
        for i in range(0, len(train), batch):
            opt.zero_grad(set_to_none=True)
            ce, n = loss(model, tok, train[i : i + batch])
            ce.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            train_nll += ce.item() * n
            tokens += n
            if i % 160 == 0:
                print(
                    epoch,
                    i,
                    round(train_nll / tokens, 4),
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
        model.eval()
        with torch.no_grad():
            dev_nll = count = 0
            for i in range(0, len(dev), batch):
                ce, n = loss(model, tok, dev[i : i + batch])
                dev_nll += ce.item() * n
                count += n
        item = {
            "epoch": epoch,
            "train_nll": train_nll / tokens,
            "dev_nll": dev_nll / count,
            "seconds": time.perf_counter() - start,
        }
        info["history"].append(item)
        if item["dev_nll"] < best:
            best = item["dev_nll"]
            model.save_pretrained(ADAPTER, save_embedding_layers=False)
            info["best_epoch"] = epoch
        info["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        (RESULT / "train.json").write_text(json.dumps(info, indent=2))
        print(item, flush=True)


if __name__ == "__main__":
    main()
