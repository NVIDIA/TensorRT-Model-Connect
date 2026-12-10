# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.kolors.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    (root / "text_encoder").mkdir(exist_ok=True)
    cfg = dict(
        model_type="chatglm",
        architectures=["ChatGLMModel"],
        rmsnorm=True,
        multi_query_attention=True,
        add_qkv_bias=True,
        post_layer_norm=True,
        original_rope=True,
        hidden_size=4096,
        ffn_hidden_size=13696,
        kv_channels=128,
        num_attention_heads=32,
        multi_query_group_num=2,
        num_layers=28,
        seq_length=32768,
        padded_vocab_size=65024,
        layernorm_epsilon=1e-5,
    )
    (root / "model_index.json").write_text(
        json.dumps(dict(_class_name="KolorsPipeline", text_encoder=["kolors", "ChatGLMModel"]))
    )
    (root / "text_encoder/config.json").write_text(json.dumps(cfg))
    return cfg


def test_complete_mqa_encoder_and_partial_rotary_metadata(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["num_layers"] == 28 and cfg["num_key_value_heads"] == 2
    assert cfg["rotary_dim"] == 64 and cfg["head_dim"] == 128
    assert cfg["max_sequence_length"] == 64


@pytest.mark.parametrize(
    "changes",
    [
        {"rmsnorm": False},
        {"multi_query_attention": False},
        {"original_rope": False},
        {"add_bias_linear": True},
        {"post_layer_norm": False},
        {"kv_channels": 64},
        {"multi_query_group_num": 3},
        {"layernorm_epsilon": 0},
    ],
)
def test_incompatible_component_metadata_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "text_encoder/config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize("maximum", [0, 32769, True, 1.5])
def test_profile_respects_position_capacity(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"task": "text_to_image"},
        {"quantization": "fp8"},
        {"image_height": 512},
    ],
)
def test_unsupported_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "kolors", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
