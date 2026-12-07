"""WikiText-2 perplexity and lm-eval zero-shot accuracy."""
from __future__ import annotations

import math

import torch

ZERO_SHOT_TASKS = ("arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande", "boolq")


@torch.no_grad()
def wikitext2_ppl(model, tok, seqlen: int = 2048, batch_size: int = 4, max_windows: int | None = None) -> float:
    """Perplexity over non-overlapping 2048-token windows of the WikiText-2 raw test split."""
    from datasets import load_dataset

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n = ids.numel() // seqlen
    if max_windows:
        n = min(n, max_windows)
    windows = ids[: n * seqlen].view(n, seqlen)
    dev = next(model.parameters()).device
    nll, count, chunk = 0.0, 0, 512   # lm_head on 512 positions at a time keeps memory flat
    for b in range(0, n, batch_size):
        x = windows[b:b + batch_size].to(dev)
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[:, :-1]
        y = x[:, 1:]
        for s in range(0, h.shape[1], chunk):
            logits = model.lm_head(h[:, s:s + chunk]).float()
            nll += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                     y[:, s:s + chunk].reshape(-1), reduction="sum").item()
        count += y.numel()
    return math.exp(nll / count)


def zero_shot(model, tok, tasks=ZERO_SHOT_TASKS, batch_size: int = 32, limit: int | None = None) -> dict:
    """lm-eval zero-shot. Returns {"acc": {task: acc, "mean": ...}, "acc_norm": {...}}.
    The paper reports the mean of `acc` over the six tasks."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    tasks = list(tasks)
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=batch_size)
    res = simple_evaluate(model=lm, tasks=tasks, num_fewshot=0, limit=limit)["results"]
    acc = {t: res[t].get("acc,none") for t in tasks}
    acc["mean"] = sum(acc[t] for t in tasks) / len(tasks)
    acc_norm = {t: res[t]["acc_norm,none"] for t in tasks if "acc_norm,none" in res[t]}
    return dict(acc=acc, acc_norm=acc_norm)
