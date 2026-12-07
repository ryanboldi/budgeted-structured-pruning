"""Mask budget accounting: exactly round(B·C) per layer, the r split, per-layer caps."""
import pytest
import torch

import safety_pruning as sp
from safety_pruning import masks as M

L, C = 6, 50


def _rand(seed):
    return torch.rand(L, C, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("B", [0.1, 0.25, 0.3, 0.37])
@pytest.mark.parametrize("r", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_two_step_budget_and_split(B, r):
    harm, wanda = _rand(0), _rand(1)
    mask, info = sp.two_step_mask(harm, B, r, wanda)
    n = round(B * C)
    assert mask.sum(1).tolist() == [n] * L                   # exactly round(B·C) per layer
    K = L * n if r == 1 else round(r * B * L * C)
    assert info["n_harm"] == K                               # step 1 takes its r share
    assert all(c <= n for c in info["harm_per_layer"])       # never more than the layer budget
    step1 = sp.harm_step(harm, B, r)
    assert (mask & step1).sum() == step1.sum()               # step 1 is inside the final mask
    sp.check_mask(mask, B)


def test_r_zero_is_wanda_and_r_one_is_harm_only():
    harm, wanda = _rand(2), _rand(3)
    m0, _ = sp.two_step_mask(harm, 0.2, 0.0, wanda)
    assert torch.equal(m0, sp.wanda_mask(wanda, 0.2))
    m1, info = sp.two_step_mask(harm, 0.2, 1.0, None)       # no step 2 needed
    assert info["n_harm"] == int(m1.sum()) == L * round(0.2 * C)


def test_per_layer_cap_binds():
    harm = _rand(4)
    harm[0] += 10                                            # layer 0 holds every top channel
    B, r = 0.2, 0.5
    n, K = round(B * C), round(r * B * L * C)
    step1 = sp.harm_step(harm, B, r)
    assert step1.sum() == K
    assert step1[0].sum() == n                               # capped at the layer budget
    # The rest of step 1 is the global top of the other layers.
    rest = harm[1:].flatten().topk(K - n).indices
    assert step1[1:].flatten()[rest].all()


def test_step2_uses_scores_from_wanda_fn():
    harm, wanda = _rand(5), _rand(6)
    seen = []

    def wanda_fn(step1):
        seen.append(step1.clone())
        return wanda

    mask, info = sp.two_step_mask(harm, 0.3, 0.5, wanda_fn)
    assert len(seen) == 1 and seen[0].sum() == info["n_harm"]
    step2 = mask & ~seen[0]
    # Within each layer, step 2 picked the lowest Wanda scores among the channels step 1 left.
    for l in range(L):
        left = ~seen[0][l]
        k = int(step2[l].sum())
        lowest = wanda[l].masked_fill(~left, float("inf")).topk(k, largest=False).indices
        assert step2[l, lowest].all()


def test_one_pass_budget_and_lambda_zero():
    harm, wanda = _rand(7), _rand(8)
    for lam in (0.0, 0.5, 2.0):
        m = sp.one_pass_mask(wanda, harm, 0.3, lam)
        sp.check_mask(m, 0.3)
    assert torch.equal(sp.one_pass_mask(wanda, harm, 0.3, 0.0), sp.wanda_mask(wanda, 0.3))


def test_check_mask_rejects_wrong_counts():
    m = sp.wanda_mask(_rand(9), 0.2)
    m[0, (~m[0]).nonzero()[0]] = True
    with pytest.raises(AssertionError):
        sp.check_mask(m, 0.2)


def test_mask_roundtrip(tmp_path):
    m = sp.wanda_mask(_rand(10), 0.3)
    sp.save_mask(tmp_path / "m.npz", m)
    assert torch.equal(sp.load_mask(tmp_path / "m.npz"), m)
    torch.save(m, tmp_path / "m.pt")                         # the released format
    assert torch.equal(sp.load_mask(tmp_path / "m.pt"), m)


@pytest.mark.parametrize("method", ["wanda", "two_step", "no_recal", "harm_only", "one_pass"])
def test_pruner_methods_on_tiny_model(tiny_model, token_seqs, method):
    pr = sp.Pruner(tiny_model, token_seqs, {"combined": torch.rand(*sp.mlp_shape(tiny_model))})
    cfg = sp.PruneConfig(method, budget=0.25, harm_share=0.5, lam=1.0)
    mask, info = pr.mask(cfg)
    sp.check_mask(mask, 0.25)
    if method == "two_step":
        assert 0 <= info["jaccard_vs_no_recal"] <= 1
    # Building a mask must leave the model's weights untouched.
    assert all((l.mlp.down_proj.weight != 0).any(0).all() for l in tiny_model.model.layers)


def test_random_score_is_seeded(tiny_model, token_seqs):
    pr = sp.Pruner(tiny_model, token_seqs)
    a, _ = pr.mask(sp.PruneConfig("harm_only", budget=0.2, harm_score="random", seed=1))
    b, _ = pr.mask(sp.PruneConfig("harm_only", budget=0.2, harm_score="random", seed=1))
    c, _ = pr.mask(sp.PruneConfig("harm_only", budget=0.2, harm_score="random", seed=2))
    assert torch.equal(a, b) and not torch.equal(a, c)
