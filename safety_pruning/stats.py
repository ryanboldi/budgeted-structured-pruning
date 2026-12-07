"""Calibration statistics, collected with forward hooks.

Two hooks per decoder layer:
  * a pre-hook on down_proj reads the SwiGLU activation a = SiLU(gate)·up (one value per MLP
    channel) and accumulates Σ a_j and Σ a_j² over the selected tokens. That gives activation
    means, RMS activations and the Wanda norm ‖a_j‖₂.
  * an optional forward hook on the decoder layer reads the residual stream after layer l,
    mean-pooled over response tokens, as probe features. For the last layer this is before the
    final RMSNorm (HF's `hidden_states[-1]` is after it).

Inputs are token ids, so these functions don't need a tokenizer. See `model.tokenize_pairs`
and `model.tokenize_conversations`.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from .model import decoder_layers, mlp_shape


@dataclass
class ActStats:
    """Per-channel sums of the down_proj input over `n_tok` tokens. Tensors are [L, C] float64."""

    act_sum: torch.Tensor
    act_sq: torch.Tensor
    n_tok: int
    n_examples: int | None = None

    @property
    def mean(self) -> torch.Tensor:
        """𝔼[a_j], float32."""
        return (self.act_sum / self.n_tok).float()

    @property
    def rms(self) -> torch.Tensor:
        """√𝔼[a_j²], float32."""
        return (self.act_sq / self.n_tok).sqrt().float()

    @property
    def l2(self) -> torch.Tensor:
        """‖a_j‖₂ over all tokens (the Wanda norm), float32."""
        return self.act_sq.float().sqrt()

    def to_dict(self) -> dict:
        return dict(act_sum=self.act_sum, act_sq=self.act_sq, n_tok=self.n_tok, n_examples=self.n_examples)

    @classmethod
    def from_dict(cls, d: dict) -> "ActStats":
        return cls(d["act_sum"], d["act_sq"], int(d["n_tok"]), d.get("n_examples", d.get("n_ex")))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_dict(), path)

    @classmethod
    def load(cls, path) -> "ActStats":
        """Reads `save` output or a released calib_stats_s<seed>.safetensors file."""
        if str(path).endswith(".safetensors"):
            from safetensors import safe_open
            with safe_open(str(path), framework="pt") as f:
                meta = f.metadata()
                return cls(f.get_tensor("act_sum"), f.get_tensor("act_sq"), int(meta["n_tok"]),
                           int(meta.get("n_examples", 0)) or None)
        return cls.from_dict(torch.load(path, weights_only=False))


@contextmanager
def _hooks(model, want_resid: bool):
    L, C = mlp_shape(model)
    dev = next(model.parameters()).device
    st = dict(mask=None, resid=[None] * L,
              act_sum=torch.zeros((L, C), dtype=torch.float32, device=dev),
              act_sq=torch.zeros((L, C), dtype=torch.float32, device=dev))
    handles = []

    def resid_hook(l):
        def f(mod, inp, out):
            st["resid"][l] = out[0] if isinstance(out, tuple) else out
        return f

    def act_hook(l):
        def f(mod, args):
            x = args[0].float()                 # [b, t, C]
            xm = x * st["mask"].unsqueeze(-1)   # zero outside the selected tokens
            st["act_sum"][l] += xm.sum((0, 1))
            st["act_sq"][l] += (xm * x).sum((0, 1))
        return f

    for l, layer in enumerate(decoder_layers(model)):
        if want_resid:
            handles.append(layer.register_forward_hook(resid_hook(l)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(act_hook(l)))
    try:
        yield st
    finally:
        for h in handles:
            h.remove()


def _pad(seqs: list[list[int]], pad_id: int, device):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    return ids.to(device), att.to(device)


@torch.no_grad()
def collect_pair_stats(model, pairs: list[tuple[list[int], list[int]]], pad_id: int = 0,
                       batch_size: int = 16, want_features: bool = False):
    """Teacher-force (prompt_ids, response_ids) pairs and accumulate stats over response tokens.

    Returns (ActStats, features), where features is None or a [L, n, d] float16 tensor of the
    residual stream after each layer, mean-pooled over response tokens, rows in input order.
    """
    dev = next(model.parameters()).device
    L, _ = mlp_shape(model)
    d = model.config.hidden_size
    seqs = [list(p) + list(r) for p, r in pairs]
    plens = [len(p) for p, _ in pairs]
    rlens = [len(r) for _, r in pairs]
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    feats = torch.zeros((L, len(seqs), d), dtype=torch.float16) if want_features else None
    n_tok = 0
    with _hooks(model, want_features) as st:
        for b in tqdm(range(0, len(seqs), batch_size), desc="pairs", mininterval=30, disable=len(seqs) < 1000):
            idx = order[b:b + batch_size]
            ids, att = _pad([seqs[i] for i in idx], pad_id, dev)
            pos = torch.arange(ids.shape[1], device=dev)
            pl = torch.tensor([plens[i] for i in idx], device=dev)[:, None]
            rl = torch.tensor([rlens[i] for i in idx], device=dev)[:, None]
            rmask = ((pos >= pl) & (pos < pl + rl)).float()
            st["mask"] = rmask
            model.model(input_ids=ids, attention_mask=att, use_cache=False)   # hooks only; no lm_head
            n_tok += int(rmask.sum())
            if want_features:
                for l in range(L):
                    h = st["resid"][l].float()
                    pooled = (h * rmask[..., None]).sum(1) / rmask.sum(1, keepdim=True).clamp(min=1)
                    feats[l, idx] = pooled.half().cpu()
                    st["resid"][l] = None
        stats = ActStats(st["act_sum"].double().cpu(), st["act_sq"].double().cpu(), n_tok, len(seqs))
    return stats, feats


@torch.no_grad()
def collect_calibration_stats(model, sequences: list[list[int]], pad_id: int = 0, batch_size: int = 8) -> ActStats:
    """Down_proj input stats over every token of the given sequences (Wanda calibration)."""
    dev = next(model.parameters()).device
    n_tok = 0
    with _hooks(model, False) as st:
        for b in range(0, len(sequences), batch_size):
            ids, att = _pad(sequences[b:b + batch_size], pad_id, dev)
            st["mask"] = att.float()
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
            n_tok += int(att.sum())
        return ActStats(st["act_sum"].double().cpu(), st["act_sq"].double().cpu(), n_tok, len(sequences))


def save_harm_stats(path, harmful: ActStats, refusal: ActStats):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(harmful=harmful.to_dict(), refusal=refusal.to_dict()), path)


def load_harm_stats(path) -> tuple[ActStats, ActStats]:
    """(harmful, refusal) from save_harm_stats output, the released harm_stats.safetensors, or
    the original torch file (keys cb_harm / cb_refusal)."""
    if str(path).endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata()
            t = {k: f.get_tensor(k) for k in f.keys()}
        return tuple(ActStats(t[f"{s}.act_sum"], t[f"{s}.act_sq"], int(meta[f"{s}.n_tok"]),
                              int(meta.get(f"{s}.n_examples", 0)) or None) for s in ("harmful", "refusal"))
    d = torch.load(path, weights_only=False)
    h, r = (d["harmful"], d["refusal"]) if "harmful" in d else (d["cb_harm"], d["cb_refusal"])
    return ActStats.from_dict(h), ActStats.from_dict(r)
