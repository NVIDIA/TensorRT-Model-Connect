# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.modernbert_decoder.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="modernbert-decoder",
        architectures=["ModernBertDecoderForCausalLM"],
        hidden_activation="gelu",
        hidden_size=768,
        intermediate_size=1152,
        num_hidden_layers=22,
        num_attention_heads=12,
        vocab_size=50368,
        max_position_embeddings=7999,
        local_attention=128,
        global_attn_every_n_layers=3,
        norm_eps=1e-5,
        global_rope_theta=160000.0,
        local_rope_theta=160000.0,
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_alternating_attention_and_window_crossing_profile(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["max_sequence_length"] == 192
    assert cfg["layer_types"][:4] == [
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert resolve(tmp_path, 7999)["max_sequence_length"] == 7999


@pytest.mark.parametrize("maximum", [0, 8000, True, 1.5])
def test_invalid_sequence_profile_is_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_activation": "silu"},
        {"norm_bias": True},
        {"attention_bias": True},
        {"mlp_bias": True},
        {"num_attention_heads": 7},
        {"local_attention": 1},
        {"layer_types": ["full_attention"]},
        {"norm_eps": 0},
        {"rope_scaling": {"rope_type": "dynamic", "factor": 2}},
    ],
)
def test_unsupported_attention_topologies_are_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"backend": "trt_rtx"},
        {"task": "text_generation"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"dynamic_kv_cache": True},
        {"image_height": 224},
    ],
)
def test_unsupported_build_requests_fail_before_loading_weights(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "modernbert_decoder", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
