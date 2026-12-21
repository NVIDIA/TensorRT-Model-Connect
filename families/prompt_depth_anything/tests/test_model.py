# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.prompt_depth_anything.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    model = dict(
        model_type="prompt_depth_anything",
        architectures=["PromptDepthAnythingForDepthEstimation"],
        backbone_config=dict(
            model_type="dinov2",
            hidden_size=384,
            num_attention_heads=6,
            reshape_hidden_states=False,
            out_indices=[3, 6, 9, 12],
        ),
        depth_estimation_type="metric",
        reassemble_factors=[4, 2, 1, 0.5],
        reassemble_hidden_size=384,
        neck_hidden_sizes=[48, 96, 192, 384],
        patch_size=14,
    )
    processor = dict(
        size=dict(height=756, width=756),
        keep_aspect_ratio=True,
        ensure_multiple_of=14,
        resample=3,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_processor_resolution_and_four_backbone_taps(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["image_size"] == runtime["input_image_h"] == 756
    assert cfg["patch_grid"] == 54
    assert cfg["out_layer_indices"] == [2, 5, 8, 11]
    assert cfg["num_hidden_layers"] == 12


@pytest.mark.parametrize(
    "changes",
    [
        {"depth_estimation_type": "relative"},
        {"patch_size": 13},
        {"head_in_index": 0},
        {"reassemble_factors": [4, 2, 1, 1]},
        {"reassemble_hidden_size": 768},
    ],
)
def test_unsupported_topology_fails(tmp_path, changes):
    model, _ = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(model, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"keep_aspect_ratio": False},
        {"resample": 2},
        {"do_pad": True},
        {"ensure_multiple_of": 16},
        {"do_normalize": False},
        {"size": dict(height=518, width=756)},
    ],
)
def test_processor_semantics_cannot_be_overridden(tmp_path, changes):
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
        {"task": "image_to_spatial_features"},
        {"quantization": "nvfp4"},
        {"max_sequence_length": 64},
    ],
)
def test_incompatible_requests_fail_before_loading_weights(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "depth.bundle", "prompt_depth_anything", "monocular_depth", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
