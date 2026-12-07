"""Check that this package rebuilds the released masks (CPU only, no forward pass).

Recomputes the harm scores from the released harm stats and probes plus the model's down_proj
weights, then compares masks with the released ones:

  harm_only (any harm score)  exact: depends only on harm scores
  two_step / no_recal         step 1 exact (per-layer counts and channels); step 2 is checked
                              only as "the rest fits the budget", since recalibrated Wanda needs
                              a forward pass
  wanda / no_recal / one_pass with --calib-stats: compared against Wanda from the stored dense
                              calibration stats. The paper's runs recomputed those stats on the
                              GPU in each job, so a few bf16 near-ties at the boundary can flip.

  python reproduce/verify_masks.py --released DIR [--runs RUN ...] [--calib-stats FILE]

DIR is the released data (artifacts/, masks/<run_id>.npz, runs/<run_id>/config.json) or the
original layout (harm_stats.pt, probes.pt, results/<run_id>/{config.json, mask.pt}).
"""
import argparse
import json
from pathlib import Path

import torch

import safety_pruning as sp
from safety_pruning import masks as M
from safety_pruning.config import LEGACY_HARM, LEGACY_METHOD
from safety_pruning.model import load_down_weights
from safety_pruning.scores import harm_scores, wanda

NEW_HARM = {v: k for k, v in LEGACY_HARM.items()}
NEW_METHOD = {v: k for k, v in LEGACY_METHOD.items()}

DEFAULT_RUNS = ["harm_only-pfr_nsc_cb_B0.20", "harm_only-ratio_cb_B0.10", "harm_only-nsc_cb_B0.30",
                "two_step-pfr_nsc_cb_B0.20_r0.50", "two_step-pfr_nsc_cb_B0.10_r0.75",
                "no_recal-pfr_nsc_cb_B0.20_r0.50", "one_step-pfr_nsc_cb_B0.20_lam2", "wanda_only_B0.20"]


def load_config(run_dir: Path) -> sp.PruneConfig:
    c = json.load(open(run_dir / "config.json"))
    return sp.PruneConfig(method=NEW_METHOD.get(c["method"], c["method"]), budget=c["B"],
                          harm_share=c.get("r", 0.0), harm_score=NEW_HARM.get(c.get("harm"), "combined"),
                          lam=c.get("lam", 0.0), seed=c.get("seed", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--released", required=True)
    ap.add_argument("--harm-stats", default=None)
    ap.add_argument("--probes", default=None)
    ap.add_argument("--calib-stats", default=None, help="dense calibration stats (act_sq) for Wanda-based checks")
    ap.add_argument("--model", default=None)
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    a = ap.parse_args()
    R = Path(a.released)
    first = lambda *names: next((R / n for n in names if (R / n).exists()), R / names[0])  # noqa: E731
    harmful, refusal = sp.load_harm_stats(a.harm_stats or first("artifacts/harm_stats.safetensors", "harm_stats.pt"))
    probes = sp.Probes.load(a.probes or first("artifacts/probes.safetensors", "probes.pt"))
    down = load_down_weights(a.model)
    names = [n for n in sp.HARM_SCORES if n != "random"]
    H = harm_scores(down, probes, harmful, refusal, names)
    W = wanda(down, sp.ActStats.load(a.calib_stats)) if a.calib_stats else None
    ok = True
    for run in a.runs:
        d = R / "runs" / run if (R / "runs").exists() else R / "results" / run
        path = R / "masks" / f"{run}.npz" if (R / "masks" / f"{run}.npz").exists() else d / "mask.pt"
        old = sp.load_mask(path)
        cfg = load_config(d)
        info = json.load(open(d / "config.json")).get("mask_info", {})
        h = H.get(cfg.harm_score)
        if cfg.method == "harm_only":
            new, _ = sp.two_step_mask(h, cfg.budget, 1.0)
            res = dict(identical=bool(torch.equal(new, old)), diff=int((new ^ old).sum()))
        elif cfg.method in ("two_step", "no_recal"):
            step1 = M.harm_step(h, cfg.budget, cfg.harm_share)
            res = dict(step1_inside_released=bool((step1 & ~old).sum() == 0),
                       step1_per_layer_match=step1.sum(1).tolist() == info.get("harm_per_layer"),
                       budget_ok=old.sum(1).tolist() == M.layer_budget(*old.shape, cfg.budget).tolist())
            if cfg.method == "no_recal" and W is not None:
                new, _ = sp.two_step_mask(h, cfg.budget, cfg.harm_share, W)
                res.update(full_mask_diff=int((new ^ old).sum()))
        elif W is not None and cfg.method in ("wanda", "one_pass"):
            new = sp.wanda_mask(W, cfg.budget) if cfg.method == "wanda" else sp.one_pass_mask(W, h, cfg.budget, cfg.lam)
            res = dict(diff=int((new ^ old).sum()), jaccard=round(M.jaccard(new, old), 6))
        else:
            res = dict(skipped="needs --calib-stats")
        ok &= all(v for k, v in res.items() if k in ("identical", "step1_inside_released", "step1_per_layer_match",
                                                   "budget_ok"))
        print(f"{run:40s} {json.dumps(res)}", flush=True)
    print("ALL EXACT CHECKS PASSED" if ok else "SOME EXACT CHECKS FAILED")


if __name__ == "__main__":
    main()
