# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.diffllama.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="diffllama",
        architectures=["DiffLlamaForCausalLM"],
        hidden_act="silu",
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=16,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=64,
        vocab_size=128256,
        max_position_embeddings=131072,
        rope_theta=500000.0,
        rms_norm_eps=1e-5,
        rope_scaling=dict(
            rope_type="llama3",
            factor=32.0,
            low_freq_factor=1.0,
            high_freq_factor=4.0,
            original_max_position_embeddings=8192,
        ),
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_paired_head_geometry_and_scaled_frequency_metadata(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["max_sequence_length"] == 64
    assert cfg["head_dim"] == 64
    assert cfg["rope_scaling"]["factor"] == 32.0
    assert resolve(tmp_path, 128)["max_sequence_length"] == 128


@pytest.mark.parametrize("maximum", [0, 131073, True, 1.5])
def test_invalid_sequence_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


def test_unordered_rotary_transition_is_rejected(tmp_path):
    cfg = _config(tmp_path)
    cfg["rope_scaling"]["high_freq_factor"] = 0.5
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="rotary metadata"):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu"},
        {"attention_bias": True},
        {"mlp_bias": True},
        {"num_key_value_heads": 7},
        {"head_dim": 63},
        {"rms_norm_eps": 0},
        {"pretraining_tp": 2},
    ],
)
def test_incompatible_topology_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"task": "text_generation"},
        {"backend": "trt_rtx"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"image_height": 224},
        {"quantization": "nvfp4"},
    ],
)
def test_unsupported_requests_fail_before_loading_weights(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "diffllama", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
