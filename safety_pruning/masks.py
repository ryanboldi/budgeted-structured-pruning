"""Prune masks: bool [L, C], True = remove the channel.

Every method removes n = round(B·C) channels from every layer.

two_step (and no_recal, harm_only)
  step 1  remove the K channels with the highest harm score across all layers, never more than
          n in one layer. K = round(r·B·L·C), or K = L·n when r = 1 (harm score only).
  step 2  fill each layer to n with the lowest Wanda scores among its remaining channels.
          two_step recomputes Wanda on the model with the step-1 channels zeroed; no_recal uses
          dense-model Wanda. The caller supplies Wanda through `wanda_fn(step1_mask)`.
one_pass
  remove the n lowest z(s) − λ·z(h) in each layer, z standardizing within the layer.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .scores import zscore_per_layer


def layer_budget(L: int, C: int, budget: float) -> torch.Tensor:
    """round(B·C) channels per layer, as a [L] long tensor."""
    return torch.full((L,), round(budget * C), dtype=torch.long)


def harm_count(L: int, C: int, budget: float, harm_share: float) -> int:
    """K, the number of step-1 channels."""
    if harm_share >= 1:
        return int(layer_budget(L, C, budget).sum())
    return round(harm_share * budget * L * C)


def top_global(scores: torch.Tensor, k: int, cap: torch.Tensor | None = None,
               exclude: torch.Tensor | None = None) -> torch.Tensor:
    """The k highest scores over all layers, skipping a channel once its layer has `cap` chosen."""
    s = scores.clone().float()
    if exclude is not None:
        s[exclude] = -float("inf")
    L, C = s.shape
    mask = torch.zeros(L * C, dtype=torch.bool)
    if cap is None:
        mask[torch.topk(s.flatten(), k).indices] = True
        return mask.view(L, C)
    # Walk the global ranking: keep the entries whose rank within their own layer is below the
    # cap, then take the first k of those.
    order = torch.argsort(s.flatten(), descending=True, stable=True)
    lay = order // C
    rank = torch.empty_like(order)
    for l in range(L):
        pos = (lay == l).nonzero().flatten()
        rank[pos] = torch.arange(len(pos))
    kept = order[rank < torch.as_tensor(cap)[lay]][:k]
    mask[kept] = True
    return mask.view(L, C)


def bottom_per_layer(scores: torch.Tensor, counts, exclude: torch.Tensor | None = None) -> torch.Tensor:
    """The counts[l] lowest scores in each layer, skipping excluded channels."""
    s = scores.clone().float()
    if exclude is not None:
        s[exclude] = float("inf")
    mask = torch.zeros_like(s, dtype=torch.bool)
    for l in range(s.shape[0]):
        n = int(counts[l])
        if n > 0:
            mask[l, torch.topk(s[l], n, largest=False).indices] = True
    return mask


# ---------------------------------------------------------------- methods

def wanda_mask(wanda: torch.Tensor, budget: float) -> torch.Tensor:
    L, C = wanda.shape
    return bottom_per_layer(wanda, layer_budget(L, C, budget))


def harm_step(harm: torch.Tensor, budget: float, harm_share: float) -> torch.Tensor:
    """Step 1 alone: the global top-K harm channels under the per-layer cap."""
    L, C = harm.shape
    return top_global(harm, harm_count(L, C, budget, harm_share), cap=layer_budget(L, C, budget))


def two_step_mask(harm: torch.Tensor, budget: float, harm_share: float,
                  wanda_fn: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None = None):
    """Returns (mask, info).

    wanda_fn(step1_mask) -> [L, C] Wanda scores for step 2. Pass a tensor to use fixed scores
    (no recalibration). It may be None only when step 1 fills the whole budget (r = 1).
    """
    L, C = harm.shape
    n_l = layer_budget(L, C, budget)
    hmask = harm_step(harm, budget, harm_share)
    rest = n_l - hmask.sum(1)
    info = dict(n_harm=int(hmask.sum()), harm_per_layer=hmask.sum(1).tolist())
    if int(rest.sum()) == 0:
        return hmask, info
    if wanda_fn is None:
        raise ValueError("step 2 needs Wanda scores: pass wanda_fn")
    w = wanda_fn(hmask) if callable(wanda_fn) else wanda_fn
    return hmask | bottom_per_layer(w, rest, exclude=hmask), info


def one_pass_mask(wanda: torch.Tensor, harm: torch.Tensor, budget: float, lam: float) -> torch.Tensor:
    L, C = wanda.shape
    comb = zscore_per_layer(wanda) - lam * zscore_per_layer(harm)
    return bottom_per_layer(comb, layer_budget(L, C, budget))


def check_mask(mask: torch.Tensor, budget: float) -> None:
    """Raises unless every layer removes exactly round(B·C) channels."""
    L, C = mask.shape
    got = mask.sum(1)
    want = layer_budget(L, C, budget)
    if not torch.equal(got, want):
        raise AssertionError(f"per-layer counts {got.tolist()} != {int(want[0])}")


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    u = (a | b).sum().item()
    return (a & b).sum().item() / u if u else 1.0


# ---------------------------------------------------------------- storage

def save_mask(path, mask: torch.Tensor, **meta) -> None:
    """Bit-packed .npz (about 66 KB for Qwen2.5-7B instead of 530 KB)."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    m = mask.bool().cpu().numpy()
    np.savez_compressed(path, bits=np.packbits(m, axis=1), shape=np.array(m.shape),
                        **{k: np.asarray(v) for k, v in meta.items()})


def load_mask(path) -> torch.Tensor:
    """Reads save_mask output, or a torch-saved bool tensor (the released mask.pt files)."""
    path = str(path)
    if path.endswith(".npz"):
        z = np.load(path)
        L, C = z["shape"].tolist()
        return torch.from_numpy(np.unpackbits(z["bits"], axis=1, count=C).astype(bool))
    return torch.load(path, weights_only=True).bool()
