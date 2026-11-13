# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.slanet.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    model = dict(
        model_type="slanet",
        backbone_config=dict(
            model_type="pp_lcnet",
            scale=1,
            out_indices=[2, 3, 4, 5],
            out_features=["stage2", "stage3", "stage4", "stage5"],
        ),
        post_conv_out_channels=96,
    )
    processor = dict(
        size=dict(height=488, width=488),
        pad_size=dict(height=488, width=488),
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_complete_table_image_backbone_grid(tmp_path):
    _config(tmp_path)
    _, runtime = resolve(tmp_path)
    assert runtime["input_image_h"] == 488
    assert runtime["outputs"] == [dict(name="table_features", channels=96, stride=32)]


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "relu"},
        {"csp_num_blocks": 2},
        {"csp_kernel_size": 3},
        {"post_conv_out_channels": 128},
    ],
)
def test_incompatible_backbone_is_rejected(tmp_path, changes):
    model, _ = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(model, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"do_normalize": False},
        {"do_pad": False},
        {"size": dict(height=512, width=512)},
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
        {"precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"task": "image_to_text"},
        {"quantization": "fp8"},
        {"max_sequence_length": 64},
        {"image_height": 512},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "vision.bundle", "slanet", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
