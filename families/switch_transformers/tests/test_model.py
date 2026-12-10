# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.switch_transformers.model import build, relative_buckets, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "switch_transformers",
        "architectures": ["SwitchTransformersForConditionalGeneration"],
        "d_model": 768,
        "num_heads": 12,
        "d_kv": 64,
        "d_ff": 3072,
        "num_layers": 12,
        "vocab_size": 32128,
        "num_experts": 8,
        "expert_capacity": 64,
        "encoder_sparse_step": 2,
        "num_sparse_encoder_layers": 6,
        "is_gated_act": False,
        "dense_act_fn": "relu",
        "feed_forward_proj": "relu",
        "router_dtype": "float32",
        "num_selected_experts": 1,
        "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128,
        "layer_norm_epsilon": 1e-6,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_profile_is_bounded_by_single_expert_capacity(tmp_path):
    cfg = _config(tmp_path)
    assert resolve(tmp_path)["max_sequence_length"] == 64
    cfg["expert_capacity"] = 13
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert resolve(tmp_path)["max_sequence_length"] == 13
    with pytest.raises(ValueError, match="capacity"):
        resolve(tmp_path, 14)


def test_relative_buckets_match_independent_switch_reference():
    import torch
    from transformers.models.switch_transformers.modeling_switch_transformers import (
        SwitchTransformersAttention,
    )

    offsets = np.arange(-512, 513)
    expected = SwitchTransformersAttention._relative_position_bucket(
        torch.tensor(offsets), bidirectional=True, num_buckets=32, max_distance=128
    ).numpy()
    np.testing.assert_array_equal(relative_buckets(offsets, 32, 128), expected)


@pytest.mark.parametrize("maximum", [0, 65, True, 4.5])
def test_over_capacity_and_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"is_gated_act": True},
        {"dense_act_fn": "gelu"},
        {"num_selected_experts": 2},
        {"router_dtype": "bfloat16"},
        {"router_bias": True},
        {"num_sparse_encoder_layers": 5},
        {"layer_norm_epsilon": 0},
        {"expert_capacity": 0},
    ],
)
def test_unsupported_expert_and_encoder_semantics_are_rejected(tmp_path, changes):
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
        tmp_path, tmp_path / "model.bundle", "switch_transformers", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
