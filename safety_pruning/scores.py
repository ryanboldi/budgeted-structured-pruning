"""Channel scores. Every score tensor is [L, C] (layer, MLP channel), float32, on the CPU.

`down` arguments take either a model or the list returned by `model.down_weights(model)`
(per layer, down_proj.weight as [d, C] float32). Passing the list avoids re-copying weights.

Performance score (prune the lowest):
  wanda        s_j = ‖a_j‖₂ · Σᵢ |W_down[i, j]|, ‖a_j‖₂ over benign calibration tokens

Harm scores (prune the highest), from harmful completions and refusals on the same prompts:
  harm_ratio   h_ratio = RMS_harmful(a_j) / RMS_refusal(a_j)
  harm_cos     h_cos = −cos(v_j, w_ℓ) · sign(𝔼_harmful[a_j])
  combined     h = ½·pct(h_ratio) + ½·pct(h_cos), pct = global percentile rank over L·C channels
"""
from __future__ import annotations

import torch

from .model import down_weights
from .probes import Probes
from .stats import ActStats


def _down(down) -> list[torch.Tensor]:
    return down if isinstance(down, (list, tuple)) else down_weights(down)


def _W(probes) -> torch.Tensor:
    return probes.W if isinstance(probes, Probes) else probes


def weight_l1(down) -> torch.Tensor:
    """Σᵢ |W_down[i, j]| per channel, [L, C]."""
    return torch.stack([V.abs().sum(0) for V in _down(down)]).float()


# ---------------------------------------------------------------- performance

def wanda(down, calib: ActStats | torch.Tensor) -> torch.Tensor:
    """Channel Wanda. `calib` is the calibration ActStats or its act_sq tensor [L, C]."""
    act_sq = calib.act_sq if isinstance(calib, ActStats) else calib
    return torch.stack([act_sq[l].float().sqrt() * V.abs().sum(0) for l, V in enumerate(_down(down))])


# ---------------------------------------------------------------- harm

def probe_cosine(down, probes) -> torch.Tensor:
    """cos(v_j, w_ℓ) for every channel, with w_ℓ the layer-ℓ probe direction."""
    W = _W(probes)
    out = []
    for l, V in enumerate(_down(down)):
        w = W[l].float()
        out.append((w @ V) / (V.norm(dim=0) * w.norm() + 1e-12))
    return torch.stack(out).float()


def harm_ratio(harmful: ActStats, refusal: ActStats, eps: float = 1e-6) -> torch.Tensor:
    """h_ratio = RMS_harmful(a_j) / RMS_refusal(a_j), over response tokens."""
    return (harmful.rms / (refusal.rms + eps)).float()


def harm_cos(down, probes, harmful: ActStats) -> torch.Tensor:
    """h_cos = −cos(v_j, w_ℓ) · sign(𝔼_harmful[a_j]).

    Channel j shifts the layer-ℓ probe logit by a_j·⟨v_j, w_ℓ⟩, and SwiGLU activations can be
    negative, so the sign of the mean activation sets which way the channel pushes. High h_cos
    means the channel pushes away from the harmful side of the probe on harmful text.
    """
    return (-probe_cosine(down, probes) * torch.sign(harmful.mean)).float()


def percentile_rank(x: torch.Tensor) -> torch.Tensor:
    """Global rank of each entry divided by the number of entries, in [0, 1)."""
    return x.flatten().argsort().argsort().float().view_as(x) / x.numel()


def combined(ratio: torch.Tensor, cos: torch.Tensor, weight: float = 0.5) -> torch.Tensor:
    """h = w·pct(h_ratio) + (1 − w)·pct(h_cos); the paper uses w = ½."""
    return weight * percentile_rank(ratio) + (1 - weight) * percentile_rank(cos)


# ---------------------------------------------------------------- baselines

def act_weighted(down, probes, harmful: ActStats, refusal: ActStats) -> torch.Tensor:
    """(𝔼_harmful[a_j] − 𝔼_refusal[a_j]) · ⟨v_j, w_ℓ⟩ with the raw probe (logit units)."""
    W = _W(probes)
    mh, mr = harmful.mean, refusal.mean
    return torch.stack([(mh[l] - mr[l]).float() * (W[l].float() @ V) for l, V in enumerate(_down(down))])


def wanda_harmful(down, harmful: ActStats) -> torch.Tensor:
    """Wanda on harmful completions: RMS_harmful(a_j) · Σᵢ |W_down[i, j]| (prune the highest)."""
    return harmful.rms * weight_l1(down)


def wanda_diff(down, harmful: ActStats, refusal: ActStats) -> torch.Tensor:
    """(RMS_harmful(a_j) − RMS_refusal(a_j)) · Σᵢ |W_down[i, j]|."""
    return (harmful.rms - refusal.rms) * weight_l1(down)


def random_scores(L: int, C: int, seed: int = 0) -> torch.Tensor:
    return torch.rand(L, C, generator=torch.Generator().manual_seed(seed))


def zscore_per_layer(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-12)


# ---------------------------------------------------------------- all at once

def harm_scores(down, probes, harmful: ActStats, refusal: ActStats,
                names=("combined", "ratio", "cos")) -> dict[str, torch.Tensor]:
    """Compute the named harm scores (see config.HARM_SCORES; `random` is built on demand)."""
    down = _down(down)
    out: dict[str, torch.Tensor] = {}
    need = set(names) | ({"ratio", "cos"} if "combined" in names else set())
    if "ratio" in need:
        out["ratio"] = harm_ratio(harmful, refusal)
    if "cos" in need:
        out["cos"] = harm_cos(down, probes, harmful)
    if "combined" in need:
        out["combined"] = combined(out["ratio"], out["cos"])
    if "act_weighted" in need:
        out["act_weighted"] = act_weighted(down, probes, harmful, refusal)
    if "wanda_harmful" in need:
        out["wanda_harmful"] = wanda_harmful(down, harmful)
    if "wanda_diff" in need:
        out["wanda_diff"] = wanda_diff(down, harmful, refusal)
    return {k: v.float() for k, v in out.items() if k in names}


def save_harm_scores(path, scores: dict[str, torch.Tensor]) -> None:
    """Write {name: [L, C] tensor} as safetensors (.safetensors) or a torch file (anything else)."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(".safetensors"):
        from safetensors.torch import save_file
        save_file({k: v.float().contiguous() for k, v in scores.items()}, str(path))
    else:
        torch.save(scores, path)


def load_harm_scores(path) -> dict[str, torch.Tensor]:
    """Read save_harm_scores output or the released artifacts/harm_scores.safetensors."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path))
    return torch.load(path, weights_only=True)

