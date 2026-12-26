# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.sam_hq.model import build, build_engine, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = dict(
        hidden_act="gelu",
        num_channels=3,
        use_abs_pos=True,
        use_rel_pos=True,
        qkv_bias=True,
        hidden_size=768,
        num_attention_heads=12,
        num_hidden_layers=12,
        image_size=1024,
        patch_size=16,
        window_size=14,
        mlp_dim=3072,
        output_channels=256,
        global_attn_indexes=[2, 5, 8, 11],
        layer_norm_eps=1e-6,
    )
    model = dict(model_type="sam_hq", architectures=["SamHQModel"], vision_config=vision)
    processor = dict(
        size=dict(longest_edge=1024),
        pad_size=dict(height=1024, width=1024),
        resample=2,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_hq_neck_and_early_global_features(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["global_attn_indexes"][0] == 2
    assert runtime["outputs"] == [
        dict(name="image_embeddings", channels=256, stride=16),
        dict(name="early_features", channels=768, stride=16),
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu_new"},
        {"use_rel_pos": False},
        {"num_attention_heads": 5},
        {"patch_size": 15},
        {"global_attn_indexes": []},
        {"global_attn_indexes": [12]},
        {"layer_norm_eps": 0},
    ],
)
def test_incompatible_vision_topology_is_rejected(tmp_path, changes):
    model, _ = _config(tmp_path)
    model["vision_config"].update(changes)
    (tmp_path / "config.json").write_text(json.dumps(model))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"resample": 3},
        {"do_normalize": False},
        {"do_pad": False},
        {"pad_size": dict(height=512, width=512)},
        {"image_mean": [0, 0, 0]},
    ],
)
def test_processor_semantics_are_preserved(tmp_path, changes):
    _, processor = _config(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(dict(processor, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"task": "prompted_segmentation"},
        {"quantization": "fp8"},
        {"max_sequence_length": 64},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "vision.bundle", "sam_hq", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def test_engine_refuses_other_precisions():
    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        build_engine({}, {}, precision="bf16")
