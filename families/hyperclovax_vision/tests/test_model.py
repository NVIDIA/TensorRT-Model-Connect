# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.hyperclovax_vision.model import build, patch_order, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = dict(
        model_type="qwen2_5_vl_vision",
        hidden_act="silu",
        hidden_size=1280,
        depth=32,
        intermediate_size=3456,
        num_heads=16,
        out_hidden_size=5120,
        in_channels=3,
        temporal_patch_size=2,
        patch_size=14,
        spatial_merge_size=2,
        window_size=112,
        fullatt_block_indexes=[7, 15, 23, 31],
    )
    model = dict(
        model_type="hyperclovax_vision_v2",
        architectures=["HyperCLOVAXVisionV2ForConditionalGeneration"],
        vision_config=vision,
        vision_projector_type="linear",
        proj_prenorm=False,
        hidden_size=5120,
    )
    processor = dict(
        image_processor_type="Qwen2VLImageProcessor",
        resize_mode="smart_resize",
        do_convert_rgb=True,
        do_normalize=True,
        do_rescale=True,
        do_resize=True,
        patch_size=14,
        merge_size=2,
        temporal_patch_size=2,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "processor_config.json").write_text(json.dumps(dict(image_processor=processor)))
    return model, processor


def test_complete_depth_projector_and_window_order(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["depth"] == 32 and cfg["fullatt_block_indexes"] == [7, 15, 23, 31]
    assert runtime["outputs"] == [dict(name="image_features", channels=5120, stride=28)]
    order, reverse = patch_order()
    np.testing.assert_array_equal(np.sort(order), np.arange(256))
    # Each attention window is one physical 8x8 patch square, and each merger is 2x2.
    assert order[:8].tolist() == [0, 1, 16, 17, 2, 3, 18, 19]
    for window, tokens in enumerate(order.reshape(4, 64)):
        y, x = (window // 2) * 8, (window % 2) * 8
        assert set(tokens) == {row * 16 + col for row in range(y, y + 8) for col in range(x, x + 8)}
    canonical = order.reshape(64, 4)[reverse]
    assert canonical[:2].tolist() == [[0, 1, 16, 17], [2, 3, 18, 19]]
    assert canonical[8].tolist() == [32, 33, 48, 49]


@pytest.mark.parametrize(
    "changes",
    [
        {"temporal_patch_size": 1},
        {"spatial_merge_size": 1},
        {"hidden_act": "gelu"},
        {"window_size": 224},
        {"fullatt_block_indexes": [32]},
        {"num_heads": 17},
    ],
)
def test_incompatible_encoder_metadata_is_rejected(tmp_path, changes):
    model, _ = _config(tmp_path)
    model["vision_config"].update(changes)
    (tmp_path / "config.json").write_text(json.dumps(model))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"do_normalize": False},
        {"do_center_crop": True},
        {"image_mean": [0, 0, 0]},
        {"temporal_patch_size": 1},
    ],
)
def test_processor_semantics_are_preserved(tmp_path, changes):
    _, processor = _config(tmp_path)
    processor.update(changes)
    (tmp_path / "processor_config.json").write_text(json.dumps(dict(image_processor=processor)))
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
        {"image_width": 448},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path,
        tmp_path / "vision.bundle",
        "hyperclovax_vision",
        "image_to_spatial_features",
        "fp32",
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
