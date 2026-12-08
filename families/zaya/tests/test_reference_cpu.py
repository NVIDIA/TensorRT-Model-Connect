# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for the standalone Zaya PyTorch reference."""

import json

import numpy as np
import torch
from safetensors.numpy import save_file

from ..checkpoint import BF16, expected_tensors
from ..config import parse_config
from .reference import ZayaReference


def _make_synthetic_checkpoint(tmp_path, *, layer_types=("hybrid", "hybrid_sliding"), window=3):
    raw_cfg = {
        "model_type": "zaya",
        "architectures": ["ZayaForCausalLM"],
        "dtype": "bfloat16",
        "vocab_size": 256,
        "hidden_size": 16,
        "num_hidden_layers": len(layer_types),
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "moe_intermediate_size": 8,
        "num_experts": 4,
        "num_experts_per_tok": 1,
        "router_hidden_size": 8,
        "cca_time0": 2,
        "cca_time1": 2,
        "layer_types": list(layer_types),
        "sliding_window": window,
        "rope_parameters": {
            "hybrid": {
                "rope_type": "default",
                "rope_theta": 5000000.0,
                "partial_rotary_factor": 0.5,
            },
            "hybrid_sliding": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        },
        "bos_token_id": 2,
        "eos_token_id": 3,
        "pad_token_id": 0,
    }
    cfg = parse_config(raw_cfg)
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    rng = np.random.default_rng(42)
    tensors = {}
    for name, shape in expected_tensors(cfg).items():
        if name.endswith("weight") or name.endswith("proj") or name.endswith("scale"):
            arr = rng.normal(0.0, 0.2, size=shape).astype(np.float32)
            if name.endswith("scale") or name.endswith("norm.weight"):
                arr = (1.0 + 0.1 * rng.normal(size=shape)).astype(np.float32)
        elif name.endswith("temp"):
            arr = np.array([1.2, 0.8], dtype=np.float32)
        elif name.endswith("balancing_biases"):
            arr = np.zeros(shape, dtype=np.float32)
            arr[-1] = -1.0
        else:
            arr = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        tensors[name] = arr.astype(BF16)
    save_file(tensors, tmp_path / "model.safetensors")
    return cfg, tensors


def test_reference_causality_and_delayed_value_dependence(tmp_path):
    cfg, _ = _make_synthetic_checkpoint(tmp_path)
    ref = ZayaReference(tmp_path, "cpu")
    prefix = [2, 10, 20, 30]
    extended_a = ref.forward_logits([*prefix, 40, 50])
    extended_b = ref.forward_logits([*prefix, 99, 120])
    # Prefix logits must be strictly causal and independent of future tokens.
    torch.testing.assert_close(
        extended_a[: len(prefix)], extended_b[: len(prefix)], atol=1e-5, rtol=0
    )
    # Token 4 differs so position 4 logits must differ.
    assert float((extended_a[len(prefix)] - extended_b[len(prefix)]).abs().max()) > 1e-3

    # Verify delayed value slice is zero at row 0 and equals preceding row's v_proj_delayed.
    x = torch.randn(1, 4, cfg.hidden_size, dtype=torch.float32)
    _, _, v = ref.cca_projection(x, "model.layers.0.self_attn")
    v_flat = v.reshape(1, 4, cfg.kv_width)
    half_kv = cfg.kv_width // 2
    expected_delayed = ref.linear(x, "model.layers.0.self_attn.qkv_proj.v_proj_delayed")
    torch.testing.assert_close(
        v_flat[:, 0, half_kv:], torch.zeros(1, half_kv, dtype=torch.float32), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        v_flat[:, 1:, half_kv:], expected_delayed[:, :-1, :], atol=1e-6, rtol=0
    )


def test_reference_skip_expert_zeros_mlp_output(tmp_path):
    cfg, tensors = _make_synthetic_checkpoint(tmp_path, layer_types=("hybrid",), window=None)
    # Force balancing_biases to always pick the skip expert (index == num_experts).
    bias = np.full((cfg.num_experts + 1,), -10.0, dtype=np.float32)
    bias[-1] = 100.0
    tensors["model.layers.0.mlp.gate.balancing_biases"] = bias.astype(BF16)
    save_file(tensors, tmp_path / "model.safetensors")

    ref = ZayaReference(tmp_path, "cpu")
    x = torch.randn(1, 3, cfg.hidden_size, dtype=torch.float32)
    out, router_h = ref.moe(x, "model.layers.0.mlp", 0, None)
    assert router_h.shape == (1, 3, cfg.router_hidden_size)
    torch.testing.assert_close(out, torch.zeros_like(out), atol=0.0, rtol=0.0)


def test_reference_generate_stops_at_limit_and_on_eos(tmp_path):
    cfg, _ = _make_synthetic_checkpoint(tmp_path)
    ref = ZayaReference(tmp_path, "cpu")

    # Limit stop: predict non-EOS tokens and stop at max_new_tokens.
    non_eos_logits = torch.full((1, cfg.vocab_size), -10.0, dtype=torch.float32)
    non_eos_logits[0, 17] = 10.0
    ref.forward_logits = lambda tokens: non_eos_logits.expand(len(tokens), -1)
    at_limit = ref.generate([2, 10, 20], max_new_tokens=4, vocab_limit=256)
    assert at_limit == [17, 17, 17, 17]

    # EOS stop: emit non-EOS on step 0 and EOS on step 1, ending early despite max_new_tokens=5.
    eos_logits = torch.full((1, cfg.vocab_size), -10.0, dtype=torch.float32)
    eos_logits[0, cfg.eos_token_id] = 10.0
    calls = {"count": 0}

    def scripted_logits(tokens):
        step = calls["count"]
        calls["count"] += 1
        row = non_eos_logits if step == 0 else eos_logits
        return row.expand(len(tokens), -1)

    ref.forward_logits = scripted_logits
    stopped = ref.generate([2, 10], max_new_tokens=5, vocab_limit=256)
    assert stopped == [17, cfg.eos_token_id]

    # Nonfinite logits are rejected before argmax.
    import pytest

    nan_logits = torch.full((1, cfg.vocab_size), float("nan"), dtype=torch.float32)
    ref.forward_logits = lambda tokens: nan_logits.expand(len(tokens), -1)
    with pytest.raises(ValueError, match="nonfinite"):
        ref.generate([2, 10], max_new_tokens=2, vocab_limit=256)
