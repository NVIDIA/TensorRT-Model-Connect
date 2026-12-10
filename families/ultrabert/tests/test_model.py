# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.ultrabert.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="ultrabert",
        architectures=["UltrabertModel"],
        hidden_act="silu",
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=49160,
        rms_norm_eps=1e-6,
        attention_windows=[128, 128, None] * 8,
        rope_theta=[10000.0, 10000.0, 2560000.0] * 8,
        decision=dict(max_len=32768),
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_layer_windows_and_rotary_bases_preserve_order(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["max_sequence_length"] == 192
    assert cfg["attention_windows"][:3] == [128, 128, None]
    assert cfg["rope_theta"][:3] == [10000.0, 10000.0, 2560000.0]
    assert resolve(tmp_path, 256)["max_sequence_length"] == 256


@pytest.mark.parametrize("maximum", [0, 32769, True, 1.5])
def test_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"attention_windows": [128]},
        {"attention_windows": [0] * 24},
        {"rope_theta": [10000.0]},
        {"rope_theta": [float("nan")] * 24},
        {"decision": {}},
        {"head_dim": 127},
        {"num_key_value_heads": 3},
        {"hidden_act": "gelu"},
        {"attention_bias": True},
        {"rms_norm_eps": 0},
    ],
)
def test_incompatible_layer_configuration_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"task": "structured_decision"},
        {"backend": "trt_rtx"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"image_height": 224},
        {"quantization": "fp8"},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "ultrabert", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
