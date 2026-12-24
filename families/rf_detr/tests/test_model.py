# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.rf_detr.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    backbone = dict(
        model_type="rf_detr_dinov2",
        hidden_act="gelu",
        apply_layernorm=True,
        reshape_hidden_states=True,
        qkv_bias=True,
        num_channels=3,
        hidden_size=384,
        num_attention_heads=6,
        num_hidden_layers=12,
        patch_size=14,
        image_size=518,
        num_windows=4,
        layer_norm_eps=1e-6,
        out_indices=[2, 5, 8, 11],
        window_block_indexes=[0, 1, 3, 4, 6, 7, 9, 10],
    )
    model = dict(
        model_type="rf_detr", architectures=["RfDetrForObjectDetection"], backbone_config=backbone
    )
    processor = dict(
        size=dict(height=560, width=560),
        resample=2,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_window_blocks_and_normalized_stage_maps(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["input_size"] == 560
    assert cfg["image_size"] == 518
    assert [m["name"] for m in runtime["outputs"]] == ["stage2", "stage5", "stage8", "stage11"]
    assert all(m["channels"] == 384 and m["stride"] == 14 for m in runtime["outputs"])


@pytest.mark.parametrize(
    "changes",
    [
        {"num_windows": 2},
        {"window_block_indexes": []},
        {"out_indices": [2, 5, 8, 8]},
        {"hidden_act": "silu"},
        {"apply_layernorm": False},
        {"qkv_bias": False},
        {"layer_norm_eps": 0},
    ],
)
def test_backbone_topology_is_explicit(tmp_path, changes):
    model, _ = _config(tmp_path)
    model["backbone_config"].update(changes)
    (tmp_path / "config.json").write_text(json.dumps(model))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"resample": 3},
        {"do_normalize": False},
        {"size": dict(height=518, width=518)},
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
        {"task": "object_detection"},
        {"quantization": "int8"},
        {"max_sequence_length": 64},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "vision.bundle", "rf_detr", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
