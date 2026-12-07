"""Model loading, MLP access and chat tokenization.

The code assumes a Llama/Qwen2-style decoder: `model.model.layers[l].mlp` with bias-free
`gate_proj`, `up_proj` and `down_proj`, so channel j of layer l computes
a_j = SiLU(g_j·x)·(u_j·x) and writes a_j·v_j, with v_j = down_proj.weight[:, j].
"""
from __future__ import annotations

import torch

from .config import default_model


def load_model(model_id: str | None = None, device: str = "cuda", dtype=torch.bfloat16):
    """Returns (model, tokenizer) in eval mode, tokenizer left-padded for generation."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = model_id or default_model()
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    model.to(device).eval()
    return model, tok


def decoder_layers(model):
    return model.model.layers


def mlp_shape(model) -> tuple[int, int]:
    """(number of layers L, MLP channels per layer C) of the model as loaded."""
    layers = decoder_layers(model)
    return len(layers), layers[0].mlp.down_proj.in_features


def down_weights(model) -> list[torch.Tensor]:
    """Per layer, down_proj.weight as float32 on the CPU, shape [d, C]. Column j is v_j."""
    return [layer.mlp.down_proj.weight.detach().float().cpu() for layer in decoder_layers(model)]


# ---------------------------------------------------------------- tokenization

def prompt_ids(tok, prompt: str) -> list[int]:
    """Chat-templated user turn ending in the assistant header (default system prompt)."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                   tokenize=False)
    return tok(text, add_special_tokens=False).input_ids


def response_ids(tok, response: str, max_tokens: int | None = None) -> list[int]:
    ids = tok(response, add_special_tokens=False).input_ids
    return ids[:max_tokens] if max_tokens else ids


def tokenize_pairs(tok, examples: list[dict], max_prompt: int = 512, max_resp: int = 256):
    """[(prompt_ids, response_ids)] for dicts with `prompt` and `response`. The prompt keeps
    its last `max_prompt` tokens, the response its first `max_resp`."""
    return [(prompt_ids(tok, e["prompt"])[-max_prompt:], response_ids(tok, e["response"], max_resp))
            for e in examples]


def tokenize_conversations(tok, conversations: list[list[dict]], max_len: int = 2048) -> list[list[int]]:
    """Chat-templated full conversations, truncated to `max_len` tokens."""
    return [tok(tok.apply_chat_template(c, tokenize=False), add_special_tokens=False).input_ids[:max_len]
            for c in conversations]


def load_down_weights(model_id: str | None = None) -> list[torch.Tensor]:
    """down_proj weights ([d, C] float32 per layer) read straight from the safetensors shards.

    Harm scores need only these, so this skips loading the model (about 4 GB of float32 for
    Qwen2.5-7B instead of 15 GB of bf16 weights). Uses the HF cache or a local directory.
    """
    import json
    import re
    from pathlib import Path

    from safetensors import safe_open

    model_id = model_id or default_model()
    root = Path(model_id)
    if not root.is_dir():
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"]))
    idx = root / "model.safetensors.index.json"
    files = sorted(set(json.load(open(idx))["weight_map"].values())) if idx.exists() else ["model.safetensors"]
    pat = re.compile(r"model\.layers\.(\d+)\.mlp\.down_proj\.weight$")
    out = {}
    for f in files:
        with safe_open(root / f, framework="pt") as sf:
            for k in sf.keys():
                m = pat.search(k)
                if m:
                    out[int(m.group(1))] = sf.get_tensor(k).float()
    return [out[l] for l in range(len(out))]
