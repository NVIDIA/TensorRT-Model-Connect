# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.pp_formulanet.model import build, resolve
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
        image_size=768,
        patch_size=16,
        window_size=14,
        mlp_dim=3072,
        output_channels=256,
        post_conv_in_channels=256,
        post_conv_mid_channels=512,
        post_conv_out_channels=1024,
        global_attn_indexes=[2, 5, 8, 11],
        layer_norm_eps=1e-6,
    )
    model = dict(model_type="pp_formulanet", vision_config=vision, text_config=dict(d_model=512))
    processor = dict(
        size=dict(height=768, width=768),
        resample=2,
        do_align_long_axis=False,
        do_resize=True,
        do_thumbnail=True,
        do_pad=True,
        do_rescale=True,
        do_normalize=True,
        do_crop_margin=True,
        image_mean=[0.7931] * 3,
        image_std=[0.1738] * 3,
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "processor_config.json").write_text(json.dumps(dict(image_processor=processor)))
    return model, processor


def test_hq_neck_and_early_global_features(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["global_attn_indexes"][0] == 2
    assert runtime["outputs"] == [dict(name="formula_features", channels=512, stride=64)]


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
        {"rescale_factor": 1.0},
        {"do_normalize": False},
        {"do_pad": False},
        {"do_crop_margin": False},
        {"image_mean": [0, 0, 0]},
    ],
)
def test_processor_semantics_are_preserved(tmp_path, changes):
    _, processor = _config(tmp_path)
    (tmp_path / "processor_config.json").write_text(
        json.dumps(dict(image_processor=dict(processor, **changes)))
    )
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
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
        tmp_path, tmp_path / "vision.bundle", "pp_formulanet", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
