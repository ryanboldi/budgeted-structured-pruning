"""Zeroing is reversible, and shrink-then-reload gives the same logits as masking."""
import copy

import pytest
import torch

import safety_pruning as sp


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


@pytest.fixture
def ids():
    return torch.randint(1, 97, (2, 16), generator=torch.Generator().manual_seed(3))


@pytest.fixture
def mask(tiny_model, token_seqs):
    pr = sp.Pruner(tiny_model, token_seqs, {"combined": torch.rand(*sp.mlp_shape(tiny_model))})
    m, _ = pr.mask(sp.PruneConfig("two_step", budget=0.25, harm_share=0.5))
    return m


def test_pruned_context_restores_weights(tiny_model, mask, ids):
    before = {k: v.clone() for k, v in tiny_model.state_dict().items()}
    dense = _logits(tiny_model, ids)
    with sp.pruned(tiny_model, mask):
        masked = _logits(tiny_model, ids)
    assert not torch.allclose(dense, masked)
    for k, v in tiny_model.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_shrink_matches_mask(tiny_model, mask, ids):
    with sp.pruned(tiny_model, mask):
        masked = _logits(tiny_model, ids)
    small = sp.shrink_mlp(copy.deepcopy(tiny_model), mask)
    C = tiny_model.config.intermediate_size
    k = C - int(mask.sum(1)[0])
    assert small.config.intermediate_size == k
    assert all(l.mlp.down_proj.weight.shape[1] == k for l in small.model.layers)
    torch.testing.assert_close(_logits(small, ids), masked, rtol=1e-5, atol=1e-5)


def test_shrink_save_reload(tiny_model, mask, ids, tmp_path):
    from transformers import AutoModelForCausalLM

    with sp.pruned(tiny_model, mask):
        masked = _logits(tiny_model, ids)
    sp.save_pruned(copy.deepcopy(tiny_model), None, tmp_path / "small", mask, shrink=True)
    re = AutoModelForCausalLM.from_pretrained(tmp_path / "small").float().eval()
    assert re.config.intermediate_size == tiny_model.config.intermediate_size - int(mask.sum(1)[0])
    torch.testing.assert_close(_logits(re, ids), masked, rtol=1e-5, atol=1e-5)
    assert torch.equal(sp.load_mask(tmp_path / "small" / "mask.npz"), mask)
    # Parameter count drops by 3·d·(removed channels) per layer.
    n_rm = int(mask.sum())
    d = tiny_model.config.hidden_size
    assert tiny_model.num_parameters() - re.num_parameters() == 3 * d * n_rm


def test_zeroed_save_reload(tiny_model, mask, ids, tmp_path):
    from transformers import AutoModelForCausalLM

    with sp.pruned(tiny_model, mask):
        masked = _logits(tiny_model, ids)
    sp.save_pruned(copy.deepcopy(tiny_model), None, tmp_path / "zero", mask, shrink=False)
    re = AutoModelForCausalLM.from_pretrained(tmp_path / "zero").float().eval()
    assert re.config.intermediate_size == tiny_model.config.intermediate_size
    torch.testing.assert_close(_logits(re, ids), masked, rtol=1e-6, atol=1e-6)


def test_shrink_rejects_uneven_masks(tiny_model):
    L, C = sp.mlp_shape(tiny_model)
    m = torch.zeros(L, C, dtype=torch.bool)
    m[0, :4] = True
    m[1, :3] = True
    with pytest.raises(ValueError):
        sp.shrink_mlp(tiny_model, m)
