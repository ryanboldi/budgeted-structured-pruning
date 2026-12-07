"""Score shapes and signs, stats collection, probes."""
import numpy as np
import pytest
import torch

import safety_pruning as sp
from safety_pruning import scores as S
from safety_pruning.stats import ActStats


def _stats(mean, rms, n=10):
    mean, rms = torch.as_tensor(mean, dtype=torch.float64), torch.as_tensor(rms, dtype=torch.float64)
    return ActStats(act_sum=mean * n, act_sq=rms ** 2 * n, n_tok=n)


def test_pair_stats_shapes_and_batch_invariance(tiny_model, token_pairs):
    L, C = sp.mlp_shape(tiny_model)
    st1, f1 = sp.collect_pair_stats(tiny_model, token_pairs, batch_size=1, want_features=True)
    st4, f4 = sp.collect_pair_stats(tiny_model, token_pairs, batch_size=4, want_features=True)
    assert st1.act_sum.shape == st1.act_sq.shape == (L, C)
    assert st1.n_tok == sum(len(r) for _, r in token_pairs)
    assert f1.shape == (L, len(token_pairs), tiny_model.config.hidden_size)
    # Padding and length-sorting must not change the stats or the row order of the features.
    torch.testing.assert_close(st1.act_sq, st4.act_sq, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(st1.act_sum, st4.act_sum, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(f1.float(), f4.float(), rtol=1e-2, atol=1e-2)
    assert (st1.act_sq >= 0).all()


def test_calibration_stats_count_every_token(tiny_model, token_seqs):
    st = sp.collect_calibration_stats(tiny_model, token_seqs, batch_size=3)
    assert st.n_tok == sum(map(len, token_seqs))
    assert st.l2.shape == sp.mlp_shape(tiny_model)


def test_wanda_matches_formula(tiny_model, token_seqs):
    st = sp.collect_calibration_stats(tiny_model, token_seqs)
    w = sp.wanda(tiny_model, st)
    L, C = sp.mlp_shape(tiny_model)
    assert w.shape == (L, C) and w.dtype == torch.float32
    assert (w >= 0).all()
    V = tiny_model.model.layers[1].mlp.down_proj.weight.detach().float()
    torch.testing.assert_close(w[1], st.act_sq[1].float().sqrt() * V.abs().sum(0))


def test_wanda_of_zeroed_channels_is_zero(tiny_model, token_seqs):
    pr = sp.Pruner(tiny_model, token_seqs)
    L, C = pr.L, pr.C
    mask = torch.zeros(L, C, dtype=torch.bool)
    mask[:, :5] = True
    w = pr.recalibrated_wanda(mask)
    assert torch.all(w[mask] == 0)
    assert torch.all(w[~mask] > 0)


def test_harm_ratio_shape_and_direction():
    harmful = _stats([[0.0, 0.0, 0.0]], [[2.0, 1.0, 0.5]])
    refusal = _stats([[0.0, 0.0, 0.0]], [[1.0, 1.0, 1.0]])
    h = sp.harm_ratio(harmful, refusal)
    assert h.shape == (1, 3)
    torch.testing.assert_close(h, torch.tensor([[2.0, 1.0, 0.5]]), rtol=1e-5, atol=1e-5)


def test_harm_cos_signs():
    # One layer, d = 4, C = 3: v0 = +e0, v1 = −e0, v2 = e1; probe w = e0.
    V = torch.zeros(4, 3)
    V[0, 0], V[0, 1], V[1, 2] = 1.0, -1.0, 1.0
    W = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    pos = _stats([[1.0, 1.0, 1.0]], [[1.0, 1.0, 1.0]])
    h = sp.harm_cos([V], W, pos)
    # A channel that writes toward the harmful side (cos > 0, positive activation) scores low.
    torch.testing.assert_close(h, torch.tensor([[-1.0, 1.0, 0.0]]))
    # Flipping the activation sign flips which way the channel pushes, so the score flips.
    neg = _stats([[-1.0, 1.0, 1.0]], [[1.0, 1.0, 1.0]])
    torch.testing.assert_close(sp.harm_cos([V], W, neg), torch.tensor([[1.0, 1.0, 0.0]]))


def test_percentile_rank_and_combined():
    x = torch.tensor([[3.0, 1.0], [2.0, 0.0]])
    p = sp.percentile_rank(x)
    torch.testing.assert_close(p, torch.tensor([[0.75, 0.25], [0.5, 0.0]]))
    y = -x
    c = sp.combined(x, y)
    torch.testing.assert_close(c, torch.full_like(x, 0.375))   # opposite rankings average out
    assert ((c >= 0) & (c < 1)).all()


def test_harm_scores_on_model(tiny_model, token_pairs):
    L, C = sp.mlp_shape(tiny_model)
    harmful, _ = sp.collect_pair_stats(tiny_model, token_pairs[:2])
    refusal, _ = sp.collect_pair_stats(tiny_model, token_pairs[2:])
    W = torch.randn(L, tiny_model.config.hidden_size, generator=torch.Generator().manual_seed(0))
    out = sp.harm_scores(tiny_model, W, harmful, refusal,
                         names=("combined", "ratio", "cos", "act_weighted", "wanda_harmful", "wanda_diff"))
    assert set(out) == {"combined", "ratio", "cos", "act_weighted", "wanda_harmful", "wanda_diff"}
    for v in out.values():
        assert v.shape == (L, C) and v.dtype == torch.float32 and torch.isfinite(v).all()
    assert (out["ratio"] > 0).all()
    assert (out["cos"].abs() <= 1 + 1e-6).all()
    assert ((out["combined"] >= 0) & (out["combined"] < 1)).all()
    torch.testing.assert_close(out["combined"], S.combined(out["ratio"], out["cos"]))


def test_probes_recover_direction_in_raw_space():
    rng = np.random.default_rng(0)
    L, n, d = 2, 400, 6
    scale = np.array([1, 10, 0.1, 1, 1, 1.0])
    X = rng.normal(size=(L, n, d)) * scale
    true = np.array([1.0, 0, 0, 0, 0, 0])
    y = (X[0] @ true > 0).astype(int)
    X[1] = X[0]
    split = np.array(["train"] * 300 + ["val"] * 100)
    pr = sp.fit_probes(X.astype(np.float16), y, split, c_grid=(1.0,))
    assert pr.W.shape == (L, d) and pr.b.shape == (L,)
    assert pr.metrics[0]["val"]["acc"] > 0.95
    w = pr.W[0].numpy()
    assert w @ true / np.linalg.norm(w) > 0.9   # raw-space direction points along the true one
