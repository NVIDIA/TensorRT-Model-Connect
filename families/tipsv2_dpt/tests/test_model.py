# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.tipsv2_dpt.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = dict(
        model_type="tipsv2_vision_model",
        hidden_act="gelu",
        qkv_bias=True,
        apply_layernorm=True,
        num_channels=3,
        num_register_tokens=1,
        image_size=448,
        patch_size=14,
        hidden_size=768,
        num_attention_heads=12,
        num_hidden_layers=12,
        mlp_ratio=4,
        out_indices=[3, 6, 9, 12],
        layer_norm_eps=1e-6,
    )
    model = dict(model_type="tipsv2_dpt", architectures=["TIPSv2DPTModel"], backbone_config=vision)
    processor = dict(
        size=dict(height=448, width=448),
        resample=2,
        do_normalize=False,
        do_rescale=True,
        do_resize=True,
        do_convert_rgb=True,
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_register_token_and_dpt_feature_taps_are_preserved(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["num_register_tokens"] == 1
    assert [m["name"] for m in runtime["outputs"]] == ["stage3", "stage6", "stage9", "stage12"]
    assert runtime["image_mean"] == [0.0] * 3 and runtime["image_std"] == [1.0] * 3


@pytest.mark.parametrize(
    "changes",
    [
        {"num_register_tokens": 0},
        {"hidden_act": "silu"},
        {"qkv_bias": False},
        {"num_attention_heads": 5},
        {"out_indices": [0, 6, 9, 12]},
        {"layer_norm_eps": 0},
    ],
)
def test_incompatible_vision_topology_is_rejected(tmp_path, changes):
    model, _ = _config(tmp_path)
    model["backbone_config"].update(changes)
    (tmp_path / "config.json").write_text(json.dumps(model))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"do_normalize": True},
        {"do_rescale": False},
        {"resample": 3},
        {"size": dict(height=224, width=224)},
    ],
)
def test_raw_rgb_processor_semantics_are_preserved(tmp_path, changes):
    _, processor = _config(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(dict(processor, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"task": "monocular_depth"},
        {"quantization": "fp8"},
        {"max_sequence_length": 64},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "vision.bundle", "tipsv2_dpt", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
