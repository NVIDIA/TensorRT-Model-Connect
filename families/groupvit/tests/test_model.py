# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.groupvit.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="groupvit",
        architectures=["GroupViTModel"],
        projection_dim=256,
        projection_intermediate_dim=4096,
        text_config=dict(
            hidden_size=256,
            intermediate_size=1024,
            num_hidden_layers=12,
            num_attention_heads=4,
            vocab_size=49408,
            max_position_embeddings=77,
            hidden_act="quick_gelu",
            eos_token_id=2,
            layer_norm_eps=1e-5,
        ),
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_text_profile_preserves_tower_width_and_position_limits(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["hidden_size"] == 256
    assert cfg["max_sequence_length"] == 64
    assert resolve(tmp_path, 77)["max_sequence_length"] == 77


@pytest.mark.parametrize("maximum", [0, 78, True, 1.5])
def test_position_table_boundaries_are_enforced(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu"},
        {"num_attention_heads": 7},
        {"layer_norm_eps": 0},
    ],
)
def test_incompatible_text_semantics_are_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    cfg["text_config"].update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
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
        tmp_path, tmp_path / "model.bundle", "groupvit", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
