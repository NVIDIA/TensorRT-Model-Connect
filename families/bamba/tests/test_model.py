# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.bamba.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="bamba",
        architectures=["BambaForCausalLM"],
        hidden_act="silu",
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=128256,
        max_position_embeddings=4096,
        mamba_d_state=128,
        mamba_d_conv=4,
        mamba_d_head=64,
        mamba_n_heads=128,
        mamba_expand=2,
        mamba_n_groups=1,
        mamba_conv_bias=True,
        rms_norm_eps=1e-5,
        attn_rotary_emb=64,
        attn_layer_indices=[9, 18, 27],
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_hybrid_order_state_dimensions_and_partial_rotary(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["attn_layer_indices"] == [9, 18, 27]
    assert cfg["head_dim"] == 128 and cfg["rotary_dim"] == 64
    assert cfg["mamba_n_heads"] * cfg["mamba_d_head"] == 8192
    assert cfg["max_sequence_length"] == 64
    assert resolve(tmp_path, 4096)["max_sequence_length"] == 4096


def test_normalized_architecture_matches_discovery(tmp_path):
    cfg = _config(tmp_path)
    cfg["architectures"] = "BambaForCausalLM"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert resolve(tmp_path)["model_type"] == "bamba"


@pytest.mark.parametrize(
    "changes",
    [
        {"mamba_n_groups": 2},
        {"mamba_proj_bias": True},
        {"hidden_act": "gelu"},
        {"mamba_n_heads": 64},
        {"attn_rotary_emb": 128},
        {"attn_rotary_emb": 64.0},
        {"attn_layer_indices": [32]},
        {"rms_norm_eps": 0},
        {"attention_bias": True},
    ],
)
def test_incompatible_hybrid_semantics_are_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize("length", [0, 4097, True, 1.5])
def test_profile_is_bounded_by_checkpoint_positions(tmp_path, length):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, length)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"task": "text_generation"},
        {"quantization": "nvfp4"},
        {"image_height": 512},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "bamba", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
