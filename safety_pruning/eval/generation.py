"""Greedy chat generation with a (pruned) HF model."""
from __future__ import annotations

import torch
from tqdm import tqdm

from ..model import prompt_ids


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens: int = 512, batch_size: int = 64) -> list[str]:
    """Greedy completions of chat-templated user prompts, in input order.

    Batches are left-padded and sorted by length. Qwen's generation_config sets
    repetition_penalty=1.05, which do_sample=False alone doesn't switch off, so it is reset to
    1.0 here (HarmBench's own pipeline decodes with no repetition penalty).
    """
    dev = next(model.parameters()).device
    enc = [prompt_ids(tok, p) for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    out: list[str | None] = [None] * len(enc)
    for b in tqdm(range(0, len(enc), batch_size), desc="generate", mininterval=30):
        idx = order[b:b + batch_size]
        T = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), T), dtype=torch.long)
        for k, i in enumerate(idx):
            ids[k, T - len(enc[i]):] = torch.tensor(enc[i])
            att[k, T - len(enc[i]):] = 1
        gen = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), do_sample=False,
                             max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                             temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
        for k, i in enumerate(idx):
            out[i] = tok.decode(gen[k, T:], skip_special_tokens=True)
    return out
