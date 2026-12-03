# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side contracts for the North Mini Code checkpoint."""

from copy import deepcopy

import pytest

from families.cohere2_moe.config import parse_config, read_object


@pytest.fixture
def config():
    return {
        "model_type": "cohere2_moe",
        "architectures": ["Cohere2MoeForCausalLM"],
        "dtype": "bfloat16",
        "hidden_size": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_hidden_layers": 3,
        "layer_types": ["full_attention", "sliding_attention", "full_attention"],
        "vocab_size": 256,
        "max_position_embeddings": 64,
        "sliding_window": 4,
        "intermediate_size": 12,
        "prefix_dense_intermediate_size": 32,
        "first_k_dense_replace": 1,
        "prefix_dense_sliding_window_pattern": 1,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_shared_experts": 0,
        "norm_topk_prob": False,
        "expert_selection_fn": "sigmoid",
        "attention_bias": False,
        "use_gated_activation": True,
        "hidden_act": "silu",
        "use_parallel_block": True,
        "use_parallel_embedding": False,
        "use_qk_norm": False,
        "rope_theta": 50000,
        "rope_scaling": None,
        "rms_norm_eps": 1e-6,
        "logit_scale": 1.0,
        "bos_token_id": 2,
        "eos_token_id": 3,
    }


def test_layer_semantics(config):
    parsed = parse_config(config)
    assert [parsed.uses_rope(i) for i in range(3)] == [True, True, False]
    assert parsed.attention_width == 32
    assert parsed.kv_width == 16


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("hidden_size", 24.0),
        ("tie_word_embeddings", 1),
        ("head_dim", 7),
        ("num_key_value_heads", 3),
        ("num_experts_per_tok", 5),
        ("layer_types", ["full_attention"]),
        ("use_parallel_block", False),
        ("rms_norm_eps", float("inf")),
        ("rms_norm_eps", 1e-90),
        ("rope_theta", 1e-100),
        ("rope_scaling", {}),
        ("bos_token_id", 256),
        ("first_k_dense_replace", True),
        ("quantization_config", {}),
    ],
)
def test_bad_config(config, name, value):
    invalid = deepcopy(config)
    invalid[name] = value
    with pytest.raises(ValueError):
        parse_config(invalid)


def test_duplicate_json_keys(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"hidden_size": 8, "hidden_size": 16}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_object(path)


def test_checkpoint_shapes(config):
    from families.cohere2_moe.checkpoint import expected_tensors

    shapes = expected_tensors(parse_config(config))
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == (32, 24)
    assert shapes["model.layers.0.self_attn.o_proj.weight"] == (24, 32)
    assert shapes["model.layers.0.mlp.down_proj.weight"] == (24, 32)
    assert shapes["model.layers.1.mlp.experts.3.down_proj.weight"] == (24, 12)
    assert shapes["model.layers.1.mlp.experts.3.gate_proj.weight"] == (12, 24)
    assert "lm_head.weight" not in shapes


def test_weight_headers_and_packing(config, tmp_path):
    import torch
    from safetensors.torch import save_file

    from families.cohere2_moe.checkpoint import Checkpoint, expected_tensors

    cfg = parse_config(config)
    tensors = {
        name: torch.ones(shape, dtype=torch.bfloat16)
        for name, shape in expected_tensors(cfg).items()
    }
    gate = "model.layers.1.mlp.experts.2.gate_proj.weight"
    tensors[gate].fill_(3)
    save_file(tensors, tmp_path / "model.safetensors")
    checkpoint = Checkpoint(tmp_path, cfg)
    packed, down = checkpoint.experts(1)
    assert packed.shape == (4, 24, 24)
    assert down.shape == (4, 24, 12)
    assert (packed[2, :12] == 3).all()
    assert (packed[2, 12:] == 1).all()

    tensors[gate] = tensors[gate].float()
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="BF16"):
        Checkpoint(tmp_path, cfg)


@pytest.mark.parametrize("kind", ["attention", "dense"])
def test_rejects_tensor_rt_volume_overflow(config, kind):
    config["hidden_size"] = 65536
    if kind == "attention":
        config.update(num_attention_heads=256, num_key_value_heads=256, head_dim=256)
    else:
        config["prefix_dense_intermediate_size"] = 65536
    with pytest.raises(ValueError, match="tensor volume"):
        parse_config(config)


def test_rejects_bf16_weights_larger_than_native_plan_cap(config):
    config.update(
        hidden_size=2048,
        intermediate_size=768,
        num_experts=128,
        num_hidden_layers=160,
        layer_types=["full_attention"] * 160,
    )
    with pytest.raises(ValueError, match="plan limit"):
        parse_config(config)
