"""Safety-aware structured pruning of LLM MLP channels.

Split a pruning budget B between a harm score and Wanda: remove the r·B share of channels with
the highest harm score first, then fill each layer to its budget with Wanda.

    import safety_pruning as sp

    model, tok = sp.load_model("Qwen/Qwen2.5-7B-Instruct")
    harmful, refusal = sp.load_harm_stats("harm_stats.pt")         # or sp.collect_pair_stats(...)
    probes = sp.Probes.load("probes.pt")                            # or sp.fit_probes(...)
    h = sp.harm_scores(model, probes, harmful, refusal)["combined"]
    calib = sp.tokenize_conversations(tok, conversations)
    pruner = sp.Pruner(model, calib, {"combined": h}, pad_id=tok.pad_token_id)
    mask, info = pruner.mask(sp.PruneConfig("two_step", budget=0.2, harm_share=0.75))
    sp.save_pruned(model, tok, "qwen-pruned", mask, shrink=True)
"""
from .config import (DEFAULT_MODEL, HARM_SCORES, METHODS, CalibConfig, EvalConfig, Paths, ProbeConfig, PruneConfig,
                     StatsConfig)
from .masks import (bottom_per_layer, check_mask, harm_step, layer_budget, load_mask, one_pass_mask, save_mask,
                    top_global, two_step_mask, wanda_mask)
from .model import down_weights, load_model, mlp_shape, tokenize_conversations, tokenize_pairs
from .pipeline import Pruner
from .probes import Probes, fit_probes
from .prune import apply_mask, pruned, restore, save_pruned, shrink_mlp, zero_channels
from .scores import combined, harm_cos, harm_ratio, harm_scores, percentile_rank, probe_cosine, wanda
from .stats import (ActStats, collect_calibration_stats, collect_pair_stats, load_harm_stats,
                    save_harm_stats)

__version__ = "0.1.0"

__all__ = [
    # configs
    "PruneConfig", "CalibConfig", "StatsConfig", "ProbeConfig", "EvalConfig", "Paths",
    "METHODS", "HARM_SCORES", "DEFAULT_MODEL",
    # model
    "load_model", "mlp_shape", "down_weights", "tokenize_pairs", "tokenize_conversations",
    # calibration stats
    "ActStats", "collect_pair_stats", "collect_calibration_stats", "save_harm_stats", "load_harm_stats",
    # probes
    "Probes", "fit_probes",
    # scores
    "wanda", "harm_ratio", "harm_cos", "combined", "harm_scores", "probe_cosine", "percentile_rank",
    # masks
    "layer_budget", "top_global", "bottom_per_layer", "harm_step", "two_step_mask", "wanda_mask",
    "one_pass_mask", "check_mask", "save_mask", "load_mask", "Pruner",
    # applying masks
    "zero_channels", "restore", "pruned", "apply_mask", "shrink_mlp", "save_pruned",
]
