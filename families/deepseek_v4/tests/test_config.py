# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration validation tests for DeepSeek-V4."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.deepseek_v4.config import (
    COMPRESSED_SPARSE_ATTENTION,
    HASH_MOE,
    HEAVILY_COMPRESSED_ATTENTION,
    SLIDING_ATTENTION,
    TOPK_MOE,
    load_config,
)


def _v4_flash_config() -> dict:
    """Adapted from deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b1d1fe23eabc4c98b48bffcef5a386062 (MIT; see NOTICE)."""
    return {
        "architectures": ["DeepseekV4ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "expert_dtype": "fp4",
        "hc_eps": 1e-6,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "head_dim": 512,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "index_head_dim": 128,
        "index_n_heads": 64,
        "index_topk": 512,
        "max_position_embeddings": 1048576,
        "model_type": "deepseek_v4",
        "moe_intermediate_size": 2048,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts_per_tok": 6,
        "num_hidden_layers": 43,
        "num_hash_layers": 3,
        "num_key_value_heads": 1,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "q_lora_rank": 1024,
        "qk_rope_head_dim": 64,
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
        },
        "rms_norm_eps": 1e-6,
        "rope_scaling": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "type": "yarn",
        },
        "rope_theta": 10000,
        "routed_scaling_factor": 1.5,
        "scoring_func": "sqrtsoftplus",
        "sliding_window": 128,
        "swiglu_limit": 10.0,
        "tie_word_embeddings": False,
        "topk_method": "noaux_tc",
        "vocab_size": 129280,
        "compress_rope_theta": 160000,
        "compress_ratios": [0, 0] + [4, 128] * 20 + [4, 0, 0, 0],
    }


def _write(tmp_path: Path, data: dict) -> Path:
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


def test_loads_deepseek_v4_flash_0731_config(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _v4_flash_config()))
    assert cfg.num_hidden_layers == 43
    assert cfg.quantized is True
    assert cfg.fp8_block_size == (128, 128)
    assert cfg.layer_types[:4] == (
        SLIDING_ATTENTION,
        SLIDING_ATTENTION,
        COMPRESSED_SPARSE_ATTENTION,
        HEAVILY_COMPRESSED_ATTENTION,
    )
    assert cfg.mlp_layer_types[:4] == (HASH_MOE, HASH_MOE, HASH_MOE, TOPK_MOE)
    assert cfg.num_hash_layers == 3
    assert cfg.main_rope.rope_type == "default"
    assert cfg.compress_rope.rope_type == "yarn"
    assert cfg.compress_rope.attention_factor == 1.0
    assert cfg.stage_ranges(6) == [
        (0, 6),
        (6, 12),
        (12, 18),
        (18, 24),
        (24, 30),
        (30, 36),
        (36, 42),
        (42, 43),
    ]


def test_omitted_optional_fields_match_reference_defaults(tmp_path: Path) -> None:
    raw = _v4_flash_config()
    raw.pop("quantization_config")
    raw.pop("expert_dtype")
    raw.pop("compress_ratios")
    raw.pop("num_hash_layers")
    raw.pop("qk_rope_head_dim")
    raw.pop("rope_scaling")
    raw["num_hidden_layers"] = 4
    cfg = load_config(_write(tmp_path, raw))
    assert cfg.quantized is False
    assert cfg.qk_rope_head_dim == 64
    assert cfg.layer_types == (
        HEAVILY_COMPRESSED_ATTENTION,
        HEAVILY_COMPRESSED_ATTENTION,
        HEAVILY_COMPRESSED_ATTENTION,
        COMPRESSED_SPARSE_ATTENTION,
    )
    assert cfg.mlp_layer_types == (HASH_MOE, HASH_MOE, HASH_MOE, TOPK_MOE)


@pytest.mark.parametrize(
    ("mutator", "pattern"),
    [
        (lambda c: c.__setitem__("num_hidden_layers", True), "must be an int"),
        (lambda c: c.__setitem__("hidden_size", 4096.0), "must be an int"),
        (lambda c: c.__setitem__("num_key_value_heads", 2), "num_key_value_heads=1"),
        (lambda c: c.__setitem__("tie_word_embeddings", True), "tie_word_embeddings"),
        (lambda c: c.__setitem__("attention_bias", True), "attention_bias"),
        (lambda c: c.__setitem__("hidden_act", "gelu"), "hidden_act"),
        (lambda c: c.__setitem__("scoring_func", "tanh"), "scoring_func"),
        (lambda c: c.__setitem__("norm_topk_prob", False), "norm_topk_prob"),
        (lambda c: c.__setitem__("rms_norm_eps", 1e-100), "rms_norm_eps"),
        (lambda c: c.__setitem__("hc_eps", 1e-100), "hc_eps"),
        (lambda c: c.__setitem__("compress_rope_theta", 1.0), "rope_theta"),
        (lambda c: c.__setitem__("o_groups", 7), "divisible by o_groups"),
        (lambda c: c.__setitem__("qk_rope_head_dim", 65), "even integer"),
        (lambda c: c.__setitem__("quantization_config", {"quant_method": "awq"}), "quantization_config"),
        (
            lambda c: c.__setitem__(
                "quantization_config",
                {
                    "activation_scheme": "dynamic",
                    "fmt": "e4m3",
                    "quant_method": "fp8",
                    "scale_fmt": "ue8m0",
                    "weight_block_size": [128, 96],
                },
            ),
            "weight_block_size",
        ),
        (
            lambda c: c.update({"compress_rates": {"compressed_sparse_attention": 4}, "compress_rate_csa": 8}),
            "conflicts with compress_rate_csa",
        ),
        (
            lambda c: c["rope_scaling"].__setitem__("truncate", False),
            "truncate=true",
        ),
    ],
)
def test_rejects_invalid_config_fields(tmp_path: Path, mutator, pattern: str) -> None:
    raw = _v4_flash_config()
    mutator(raw)
    with pytest.raises(ValueError, match=pattern):
        load_config(_write(tmp_path, raw))


def test_partial_rotary_factor_precedence_and_nested_mismatch(tmp_path: Path) -> None:
    raw = _v4_flash_config()
    raw["partial_rotary_factor"] = 0.0625  # 512 * 0.0625 = 32, overrides qk_rope_head_dim=64
    cfg = load_config(_write(tmp_path, raw))
    assert cfg.qk_rope_head_dim == 32

    nested_yarn = _v4_flash_config()
    nested_yarn["rope_parameters"] = {
        "main": {"rope_type": "default", "rope_theta": 10000.0},
        "compress": {
            "rope_type": "yarn",
            "rope_theta": 160000.0,
            "factor": 16.0,
            "original_max_position_embeddings": 65536,
        },
    }
    ny_dir = tmp_path / "nested_yarn"
    ny_dir.mkdir()
    ny_cfg = load_config(_write(ny_dir, nested_yarn))
    assert abs(ny_cfg.compress_rope.attention_factor - (0.1 * __import__("math").log(16.0) + 1.0)) < 1e-6

    bad = _v4_flash_config()
    bad["rope_parameters"] = {
        "main": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25},
        "compress": {"rope_type": "default", "rope_theta": 160000.0, "partial_rotary_factor": 0.125},
    }
    bad_dir = tmp_path / "nested_mismatch"
    bad_dir.mkdir()
    with pytest.raises(ValueError, match="partial_rotary_factor disagrees"):
        load_config(_write(bad_dir, bad))


def test_architecture_only_and_flat_rope_parameters(tmp_path: Path) -> None:
    arch_only = _v4_flash_config()
    arch_only.pop("model_type")
    d1 = tmp_path / "arch_only"
    d1.mkdir()
    assert load_config(_write(d1, arch_only)).num_hidden_layers == 43

    flat_rope = _v4_flash_config()
    flat_rope.pop("rope_scaling")
    flat_rope["rope_parameters"] = {
        "rope_type": "yarn",
        "rope_theta": 160000.0,
        "factor": 8.0,
        "original_max_position_embeddings": 65536,
    }
    d2 = tmp_path / "flat_rope"
    d2.mkdir()
    cfg2 = load_config(_write(d2, flat_rope))
    assert cfg2.compress_rope.rope_type == "yarn" and cfg2.compress_rope.factor == 8.0

    bad_nested = _v4_flash_config()
    bad_nested["rope_parameters"] = {"main": {"rope_type": "default"}}
    d3 = tmp_path / "bad_nested"
    d3.mkdir()
    with pytest.raises(ValueError, match="define both 'main' and 'compress'"):
        load_config(_write(d3, bad_nested))


def test_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "deepseek_v4", "model_type": "deepseek_v4"}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_config(tmp_path)
