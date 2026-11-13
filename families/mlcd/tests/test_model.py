# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.mlcd.model import build, load_weights, resolve, rotary_angles
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "mlcd",
        "architectures": ["MLCDVisionModel"],
        "hidden_act": "gelu",
        "hidden_size": 1664,
        "num_attention_heads": 16,
        "num_hidden_layers": 48,
        "intermediate_size": 8192,
        "image_size": 336,
        "patch_size": 14,
        "layer_norm_eps": 1e-5,
    }
    processor = {
        "size": {"shortest_edge": 336},
        "crop_size": {"height": 336, "width": 336},
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return cfg, processor


def test_native_resolution_and_clip_normalization_are_retained(tmp_path):
    _, processor = _config(tmp_path)
    _, runtime = resolve(tmp_path)
    assert runtime["input_image_h"] == runtime["input_image_w"] == runtime["shortest_edge"] == 336
    assert runtime["image_mean"] == processor["image_mean"]
    assert runtime["hidden_size"] == 1664


def test_rotary_quadrants_keep_class_angles_and_row_major_spatial_axes():
    angles = rotary_angles(2, 8, [0.2, 0.3, 0.4, 0.5])
    np.testing.assert_allclose(
        angles,
        [
            [0.2, 0.3, 0.4, 0.5, 0.2, 0.3, 0.4, 0.5],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0.01, 0, 0, 1, 0.01],
            [1, 0.01, 0, 0, 1, 0.01, 0, 0],
            [1, 0.01, 1, 0.01, 1, 0.01, 1, 0.01],
        ],
        atol=1e-7,
    )


def test_sharded_weights_are_bound_to_index_and_complete(tmp_path):
    from safetensors.numpy import save_file

    save_file({"a": np.array([1, 2], np.float32)}, str(tmp_path / "one.safetensors"))
    save_file({"b": np.array([3, 4], np.float32)}, str(tmp_path / "two.safetensors"))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}))
    assert set(load_weights(tmp_path)) == {"a", "b"}
    index.write_text(json.dumps({"weight_map": {"a": "../one.safetensors"}}))
    with pytest.raises(ValueError, match="basenames"):
        load_weights(tmp_path)
    index.write_text(
        json.dumps({"weight_map": {"a": "one.safetensors", "missing": "one.safetensors"}})
    )
    with pytest.raises(ValueError, match="missing indexed"):
        load_weights(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "quick_gelu"},
        {"num_key_value_groups": 2},
        {"num_attention_heads": 3},
        {"image_size": 335},
        {"layer_norm_eps": 0},
    ],
)
def test_changed_topology_is_rejected(tmp_path, changes):
    cfg, _ = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes", [{"resample": 2}, {"do_center_crop": False}, {"image_std": [1, 0, 1]}]
)
def test_changed_processor_is_rejected(tmp_path, changes):
    _, processor = _config(tmp_path)
    processor.update(changes)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"backend": "trt_rtx"},
        {"task": "image_to_class_scores"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"dynamic_kv_cache": True},
        {"max_sequence_length": 32},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "mlcd", "image_to_pooled_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
