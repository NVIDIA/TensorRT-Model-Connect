# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.video_llama_3.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = dict(
        hidden_act="gelu_pytorch_tanh",
        num_channels=3,
        hidden_size=1152,
        num_attention_heads=16,
        num_hidden_layers=27,
        intermediate_size=4304,
        patch_size=14,
        layer_norm_eps=1e-6,
    )
    model = dict(
        model_type="video_llama_3",
        architectures=["VideoLlama3ForConditionalGeneration"],
        vision_config=vision,
        text_config=dict(hidden_size=1536),
    )
    processor = dict(
        size=dict(shortest_edge=3136, longest_edge=3211264),
        resample=3,
        patch_size=14,
        temporal_patch_size=1,
        merge_size=1,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_vision_grid_rotary_width_and_projector_metadata(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["num_hidden_layers"] == 27
    assert cfg["hidden_size"] // cfg["num_attention_heads"] == 72
    assert runtime["outputs"] == [dict(name="image_features", channels=1536, stride=14)]


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu"},
        {"num_attention_heads": 5},
        {"hidden_size": 1136},
        {"patch_size": 13},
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
        {"merge_size": 2},
        {"temporal_patch_size": 2},
        {"resample": 2},
        {"image_mean": [0, 0, 0]},
        {"do_normalize": False},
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
        {"task": "image_generation"},
        {"quantization": "fp8"},
        {"max_sequence_length": 64},
        {"video_num_frames": 2},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "vision.bundle", "video_llama_3", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
