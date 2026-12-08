# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from pathlib import Path

import pytest

from families.zamba2.config import read_config, read_json, tensor_shapes


def _zamba2_7b_raw() -> dict:
    block_types = (
        ["mamba"] * 6
        + ["hybrid"]
        + ["mamba"] * 4
        + ["hybrid"]
        + (["mamba"] * 5 + ["hybrid"]) * 11
        + ["mamba"] * 3
    )
    return {
        "architectures": ["Zamba2ForCausalLM"],
        "model_type": "zamba2",
        "vocab_size": 32000,
        "hidden_size": 3584,
        "intermediate_size": 14336,
        "ffn_hidden_size": 14336,
        "attention_hidden_size": 7168,
        "attention_head_dim": 224,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "num_hidden_layers": 81,
        "layers_block_type": block_types,
        "hybrid_layer_ids": [i for i, t in enumerate(block_types) if t == "hybrid"],
        "num_mem_blocks": 2,
        "adapter_rank": 128,
        "mamba_d_state": 64,
        "mamba_d_conv": 4,
        "mamba_expand": 2,
        "mamba_ngroups": 2,
        "n_mamba_heads": 112,
        "mamba_headdim": 64,
        "max_position_embeddings": 4096,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000,
        "time_step_min": 0.001,
        "time_step_limit": None,
        "hidden_act": "gelu",
        "add_bias_linear": False,
        "use_conv_bias": True,
        "use_long_context": False,
        "use_mem_rope": True,
        "use_shared_attention_adapter": False,
        "use_shared_mlp_adapter": True,
    }


def test_reads_zamba2_7b_config_and_matches_786_tensors() -> None:
    cfg = read_config(_zamba2_7b_raw(), None)
    assert cfg.layers == 81
    assert cfg.num_hybrid_layers == 13
    assert cfg.hybrid_layer_ids == (6, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71, 77)
    assert cfg.conv_dim == 7424
    assert cfg.mamba_in_proj_width == 14704
    assert cfg.head_dim == 224
    assert cfg.capacity == 4096
    assert cfg.tie_word_embeddings is True
    assert cfg.use_mem_rope is True
    shapes = tensor_shapes(cfg)
    assert len(shapes) == 786
    assert shapes["model.embed_tokens.weight"] == (32000, 3584)
    assert shapes["model.layers.6.shared_transformer.self_attn.q_proj.weight"] == (7168, 7168)
    assert shapes["model.layers.6.shared_transformer.feed_forward.gate_up_proj_adapter_list.12.1.weight"] == (
        28672,
        128,
    )
    assert shapes["model.layers.11.shared_transformer.feed_forward.gate_up_proj_adapter_list.11.0.weight"] == (
        128,
        3584,
    )


def test_omitted_defaults_match_reference_config() -> None:
    cfg = read_config(
        {"model_type": "zamba2", "architectures": ["Zamba2ForCausalLM"]},
        requested_capacity=256,
    )
    assert cfg.vocab == 32000
    assert cfg.width == 2560
    assert cfg.intermediate == 10240
    assert cfg.layers == 54
    assert cfg.num_mem_blocks == 1
    assert cfg.use_mem_rope is False
    assert cfg.tie_word_embeddings is True
    assert cfg.capacity == 256


def test_remaps_linear_attention_layer_type_and_untied_lm_head() -> None:
    raw = _zamba2_7b_raw()
    raw["num_hidden_layers"] = 3
    raw["layers_block_type"] = ["linear_attention", "hybrid", "linear_attention"]
    raw["hybrid_layer_ids"] = [1]
    raw["num_mem_blocks"] = 1
    raw["tie_word_embeddings"] = False
    cfg = read_config(raw, 128)
    assert cfg.layers_block_type == ("mamba", "hybrid", "mamba")
    assert "lm_head.weight" in tensor_shapes(cfg)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.update(model_type="jamba"),
        lambda d: d.update(architectures=["Zamba2Model"]),
        lambda d: d.update(quantization_config={"quant_method": "fp8"}),
        lambda d: d.update(hidden_act="silu"),
        lambda d: d.update(add_bias_linear=True),
        lambda d: d.update(use_conv_bias=False),
        lambda d: d.update(use_long_context=True),
        lambda d: d.update(use_shared_attention_adapter=True),
        lambda d: d.update(use_shared_mlp_adapter=False),
        lambda d: d.update(time_step_limit=[0.001, 0.1]),
        lambda d: d.update(hidden_size=True),
        lambda d: d.update(attention_head_dim=112),
        lambda d: d.update(attention_hidden_size=3584),
        lambda d: d.update(ffn_hidden_size=9999),
        lambda d: d.update(mamba_headdim=32),
        lambda d: d.update(hybrid_layer_ids=[6, 11]),
        lambda d: d.update(layers_block_type=["mamba"] * 81),
        lambda d: d.update(rope_parameters={"rope_type": "yarn", "rope_theta": 10000}),
        lambda d: d.update(rms_norm_eps=float("nan")),
        lambda d: d.update(eos_token_id=[2]),
        lambda d: d.update(bos_token_id=None),
        lambda d: d.update(num_mem_blocks=14),
        lambda d: d.update(n_mamba_heads=2, mamba_headdim=3584),
        lambda d: d.update(hidden_size=32768, mamba_expand=8, n_mamba_heads=256, mamba_headdim=1024, attention_hidden_size=65536, attention_head_dim=512, num_attention_heads=128, num_key_value_heads=128),
    ],
)
def test_rejects_invalid_or_unsupported_configs(mutator) -> None:
    raw = copy.deepcopy(_zamba2_7b_raw())
    mutator(raw)
    with pytest.raises(ValueError):
        read_config(raw, None)


def test_rope_tables_match_float32_reference_at_last_position() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import numpy as np

    from families.zamba2.graph import _rope_tables

    raw = _zamba2_7b_raw()
    cfg = read_config(raw, None)
    cos_bits, sin_bits = _rope_tables(cfg)
    assert cos_bits.shape == (4096, 112)
    assert sin_bits.shape == (4096, 112)

    hf_cfg = transformers.Zamba2Config(**raw)
    rotary = transformers.models.zamba2.modeling_zamba2.Zamba2RotaryEmbedding(hf_cfg)
    dummy = torch.zeros((1, 1, cfg.width), dtype=torch.bfloat16)
    pos_last = torch.tensor([[cfg.capacity - 1]], dtype=torch.long)
    ref_cos, ref_sin = rotary(dummy, pos_last)
    exp_cos = ref_cos[0, 0, : cfg.head_dim // 2].contiguous().view(torch.uint16).numpy()
    exp_sin = ref_sin[0, 0, : cfg.head_dim // 2].contiguous().view(torch.uint16).numpy()
    assert np.array_equal(cos_bits[cfg.capacity - 1], exp_cos)
    assert np.array_equal(sin_bits[cfg.capacity - 1], exp_sin)


def test_read_json_rejects_duplicate_keys(tmp_path: Path) -> None:
    bad = tmp_path / "dup.json"
    bad.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Repeated JSON key"):
        read_json(bad)
