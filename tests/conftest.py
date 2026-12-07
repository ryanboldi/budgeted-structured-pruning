"""Shared fixtures: a tiny randomly initialized Qwen2 model. No downloads."""
import pytest
import torch


@pytest.fixture(scope="session")
def tiny_config():
    from transformers import Qwen2Config
    return Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                       tie_word_embeddings=False)


@pytest.fixture
def tiny_model(tiny_config):
    from transformers import Qwen2ForCausalLM
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(tiny_config).float().eval()
    # Random init leaves the MLP small; scale up so pruning changes the logits visibly.
    with torch.no_grad():
        for layer in m.model.layers:
            for lin in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                lin.weight.mul_(5)
    return m


@pytest.fixture
def token_seqs():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(1, 97, (int(n),), generator=g).tolist() for n in (12, 7, 20, 15)]


@pytest.fixture
def token_pairs():
    g = torch.Generator().manual_seed(2)
    return [(torch.randint(1, 97, (p,), generator=g).tolist(), torch.randint(1, 97, (r,), generator=g).tolist())
            for p, r in ((5, 6), (8, 3), (4, 9), (6, 6))]
