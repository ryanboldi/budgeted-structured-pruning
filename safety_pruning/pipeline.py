"""`Pruner`: builds the mask for any PruneConfig on a loaded model.

    pruner = Pruner(model, calib_sequences, harm_scores, pad_id=tok.pad_token_id)
    mask, info = pruner.mask(PruneConfig("two_step", budget=0.2, harm_share=0.75))

Dense Wanda is computed once and cached. two_step recomputes Wanda on the model with the
step-1 channels zeroed, which costs one calibration pass per config.
"""
from __future__ import annotations

import torch

from . import masks as M
from . import scores as S
from .config import PruneConfig
from .model import down_weights, mlp_shape
from .prune import pruned
from .stats import collect_calibration_stats


class Pruner:
    def __init__(self, model, calib_sequences: list[list[int]], harm_scores: dict[str, torch.Tensor] | None = None,
                 pad_id: int = 0, calib_batch: int = 8):
        self.model = model
        self.calib = calib_sequences
        self.harm_scores = dict(harm_scores or {})
        self.pad_id, self.calib_batch = pad_id, calib_batch
        self.L, self.C = mlp_shape(model)
        self._dense = None

    def _wanda_now(self) -> torch.Tensor:
        st = collect_calibration_stats(self.model, self.calib, self.pad_id, self.calib_batch)
        return S.wanda(down_weights(self.model), st)

    def dense_wanda(self) -> torch.Tensor:
        if self._dense is None:
            self._dense = self._wanda_now()
        return self._dense

    def recalibrated_wanda(self, mask: torch.Tensor) -> torch.Tensor:
        """Wanda measured on the model with `mask` zeroed."""
        with pruned(self.model, mask):
            return self._wanda_now()

    def harm(self, name: str, seed: int = 0) -> torch.Tensor:
        if name == "random":
            return S.random_scores(self.L, self.C, seed)
        if name not in self.harm_scores:
            raise KeyError(f"no harm score {name!r}; have {sorted(self.harm_scores)}")
        return self.harm_scores[name]

    def mask(self, cfg: PruneConfig) -> tuple[torch.Tensor | None, dict]:
        if cfg.method == "dense":
            return None, {}
        if cfg.method == "wanda":
            return M.wanda_mask(self.dense_wanda(), cfg.budget), {}
        h = self.harm(cfg.harm_score, cfg.seed)
        if cfg.method == "one_pass":
            return M.one_pass_mask(self.dense_wanda(), h, cfg.budget, cfg.lam), {}
        r = 1.0 if cfg.method == "harm_only" else cfg.harm_share
        if cfg.method == "no_recal":
            return M.two_step_mask(h, cfg.budget, r, self.dense_wanda())
        mask, info = M.two_step_mask(h, cfg.budget, r, self.recalibrated_wanda)
        if r < 1 and info["n_harm"] < int(mask.sum()):
            # Diagnostic: overlap of the step-2 sets chosen with and without recalibration.
            step1 = M.harm_step(h, cfg.budget, r)
            rest = M.layer_budget(self.L, self.C, cfg.budget) - step1.sum(1)
            dense2 = M.bottom_per_layer(self.dense_wanda(), rest, exclude=step1)
            info["jaccard_vs_no_recal"] = M.jaccard(mask & ~step1, dense2)
        return mask, info
