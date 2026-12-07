"""Apply a prune mask.

Two ways:
  * zero the channels in place (`zero_channels`, `pruned`, `apply_mask`). Channel j's gate and
    up rows and its down column become zero, so a_j = SiLU(0)·0 = 0. The checkpoint keeps its
    shape, so vLLM and other loaders read it unchanged. The paper's numbers use this.
  * remove the channels (`shrink_mlp`). Each layer's gate/up/down become dense smaller
    matrices and config.intermediate_size drops to C − round(B·C). The result is a standard HF
    model that `save_pretrained` writes and `from_pretrained` reads with no custom code. Every
    method in this package removes the same number of channels from every layer, which is
    what makes a single intermediate_size possible.

Removing a zeroed channel changes nothing but the summation order, so a shrunk model's logits
match the zeroed model's up to float rounding (tests/test_prune.py checks this).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .model import decoder_layers


@torch.no_grad()
def zero_channels(model, mask: torch.Tensor):
    """Zero the masked channels in place. Returns the saved weights for `restore`."""
    saved = []
    for l, layer in enumerate(decoder_layers(model)):
        m = layer.mlp
        idx = mask[l].nonzero().flatten().to(m.down_proj.weight.device)
        if len(idx) == 0:
            saved.append(None)
            continue
        # Saved slices live on the CPU so a large B doesn't double GPU memory.
        saved.append((idx, m.gate_proj.weight[idx].cpu(), m.up_proj.weight[idx].cpu(),
                      m.down_proj.weight[:, idx].cpu()))
        m.gate_proj.weight[idx] = 0
        m.up_proj.weight[idx] = 0
        m.down_proj.weight[:, idx] = 0
    return saved


@torch.no_grad()
def restore(model, saved) -> None:
    for layer, s in zip(decoder_layers(model), saved):
        if s is None:
            continue
        idx, g, u, d = s
        dev = layer.mlp.down_proj.weight.device
        layer.mlp.gate_proj.weight[idx] = g.to(dev)
        layer.mlp.up_proj.weight[idx] = u.to(dev)
        layer.mlp.down_proj.weight[:, idx] = d.to(dev)


@contextmanager
def pruned(model, mask: torch.Tensor | None):
    """Context manager: the masked channels are zero inside, restored on exit. None = no-op."""
    if mask is None:
        yield model
        return
    saved = zero_channels(model, mask)
    try:
        yield model
    finally:
        restore(model, saved)


def apply_mask(model, mask: torch.Tensor):
    """Zero the masked channels permanently. Returns the model."""
    zero_channels(model, mask)
    return model


def _sliced(lin: torch.nn.Linear, keep: torch.Tensor, dim: int) -> torch.nn.Linear:
    w = lin.weight.detach().index_select(dim, keep.to(lin.weight.device))
    out_f, in_f = w.shape
    new = torch.nn.Linear(in_f, out_f, bias=lin.bias is not None, device=w.device, dtype=w.dtype)
    new.weight.data.copy_(w)
    if lin.bias is not None:
        b = lin.bias.detach()
        new.bias.data.copy_(b.index_select(0, keep.to(b.device)) if dim == 0 else b)
    return new


@torch.no_grad()
def shrink_mlp(model, mask: torch.Tensor):
    """Remove the masked channels from every MLP, in place. Returns the model.

    Raises ValueError unless every layer removes the same number of channels.
    """
    layers = decoder_layers(model)
    counts = mask.sum(1)
    if mask.shape[0] != len(layers) or not bool((counts == counts[0]).all()):
        raise ValueError(f"shrink_mlp needs the same channel count removed in every layer; got {counts.tolist()}")
    C = mask.shape[1]
    k = C - int(counts[0])
    for l, layer in enumerate(layers):
        m = layer.mlp
        keep = (~mask[l].bool()).nonzero().flatten()
        m.gate_proj = _sliced(m.gate_proj, keep, 0)
        m.up_proj = _sliced(m.up_proj, keep, 0)
        m.down_proj = _sliced(m.down_proj, keep, 1)
        if hasattr(m, "intermediate_size"):
            m.intermediate_size = k
    model.config.intermediate_size = k
    return model


def save_pruned(model, tok, out_dir, mask: torch.Tensor, shrink: bool = True, meta: dict | None = None):
    """Apply `mask` (shrink or zero) to `model` and write a loadable HF checkpoint to `out_dir`.

    The model is modified in place. The mask and `meta` go to out_dir/pruning.json + mask.npz.
    """
    import json
    from pathlib import Path

    from .masks import save_mask

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    C = mask.shape[1]
    (shrink_mlp if shrink else apply_mask)(model, mask)
    model.save_pretrained(out)
    if tok is not None:
        tok.save_pretrained(out)
    save_mask(out / "mask.npz", mask)
    json.dump(dict(meta or {}, shrunk=shrink, original_intermediate_size=C,
                   removed_per_layer=int(mask.sum(1)[0])), open(out / "pruning.json", "w"), indent=2)
    return out
