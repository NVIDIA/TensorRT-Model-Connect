# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.granite_swa.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="granite_swa",
        architectures=["GraniteSWAForCausalLM"],
        hidden_act="silu",
        hidden_size=2560,
        intermediate_size=8192,
        num_hidden_layers=24,
        num_attention_heads=20,
        num_key_value_heads=4,
        vocab_size=100352,
        max_position_embeddings=8192,
        sliding_window=128,
        layer_types=["full_attention", "sliding_attention", "sliding_attention"] * 8,
        rms_norm_eps=1e-5,
        embedding_multiplier=12,
        residual_multiplier=0.28,
        attention_multiplier=0.0078125,
        rope_theta=10000,
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_checkpoint_scaling_and_window_order_are_preserved(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["max_sequence_length"] == 192
    assert cfg["attention_multiplier"] == 1 / 128
    assert cfg["attention_windows"][:3] == [None, 128, 128]
    assert cfg["head_dim"] == 128


@pytest.mark.parametrize("maximum", [0, 8193, True, 1.5])
def test_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu"},
        {"attention_bias": True},
        {"num_key_value_heads": 3},
        {"attention_multiplier": 0},
        {"embedding_multiplier": float("inf")},
        {"layer_types": ["full_attention"]},
        {"layer_rope_theta": [0] * 24},
        {"sliding_window": 0},
    ],
)
def test_incompatible_topology_or_scaling_is_rejected(tmp_path, changes):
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
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "granite_swa", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
