# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.umt5.model import build, relative_buckets, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "umt5",
        "architectures": ["UMT5ForConditionalGeneration"],
        "d_model": 64,
        "num_heads": 4,
        "d_kv": 16,
        "d_ff": 128,
        "num_layers": 2,
        "vocab_size": 256384,
        "is_gated_act": True,
        "dense_act_fn": "gelu_new",
        "feed_forward_proj": "gated-gelu",
        "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128,
        "layer_norm_epsilon": 1e-6,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_relative_bucket_direction_exact_region_and_saturation():
    np.testing.assert_array_equal(
        relative_buckets([-256, -128, -64, -8, -1, 0, 1, 8, 64, 128, 256], 32, 128),
        [15, 15, 14, 8, 1, 0, 17, 24, 30, 31, 31],
    )


def test_bucket_table_matches_independent_reference_at_all_offsets():
    import torch
    from transformers import UMT5Config
    from transformers.models.umt5.modeling_umt5 import UMT5Attention

    attention = UMT5Attention(UMT5Config(d_model=64, d_kv=16, num_heads=4))
    offsets = np.arange(-512, 513)
    expected = attention._relative_position_bucket(torch.tensor(offsets)).numpy()
    np.testing.assert_array_equal(relative_buckets(offsets, 32, 128), expected)


def test_default_profile_and_gated_geometry_are_preserved(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["hidden_size"] == 64
    assert cfg["max_sequence_length"] == 64
    assert cfg["num_layers"] == 2
    assert cfg["is_gated_act"] is True
    assert resolve(tmp_path, 512)["max_sequence_length"] == 512


@pytest.mark.parametrize("maximum", [0, 513, True, 4.5])
def test_invalid_sequence_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"is_gated_act": False},
        {"dense_act_fn": "gelu"},
        {"relative_attention_num_buckets": 30},
        {"relative_attention_max_distance": 8},
        {"layer_norm_epsilon": 0},
        {"num_layers": 0},
    ],
)
def test_unsupported_encoder_semantics_are_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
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
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "umt5", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
