# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.doge.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="doge",
        architectures=["DogeForCausalLM"],
        hidden_act="silu",
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32768,
        max_position_embeddings=2048,
        keep_window_size=2048,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        rope_scaling=dict(rope_type="dynamic", factor=4.0, original_max_position_embeddings=2048),
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_profile_stays_within_original_frequencies_and_unpruned_mask(tmp_path):
    _config(tmp_path)
    assert resolve(tmp_path)["max_sequence_length"] == 64
    assert resolve(tmp_path, 2048)["max_sequence_length"] == 2048


@pytest.mark.parametrize("maximum", [0, 2049, True, 1.5])
def test_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


def test_smaller_keep_window_rejects_dynamic_pruning_profile(tmp_path):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, keep_window_size=32)))
    with pytest.raises(ValueError, match="unpruned"):
        resolve(tmp_path, 33)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu"},
        {"is_moe": True},
        {"attention_bias": True},
        {"mlp_bias": True},
        {"num_key_value_heads": 3},
        {"rms_norm_eps": 0},
        {"sliding_window": 32},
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
        {"precision": "fp16"},
        {"task": "text_generation"},
        {"backend": "trt_rtx"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"image_height": 224},
        {"quantization": "fp8"},
    ],
)
def test_unsupported_requests_fail_before_loading_weights(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "doge", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
