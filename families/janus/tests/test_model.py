# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json
from unittest.mock import Mock

import pytest

from families.janus.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = dict(
        hidden_act="gelu",
        num_channels=3,
        use_qk_norm=False,
        attention_bias=True,
        hidden_size=8,
        num_attention_heads=2,
        num_hidden_layers=2,
        image_size=32,
        patch_size=16,
        num_image_tokens=4,
        projection_dim=16,
        depth=2,
        layer_norm_eps=1e-6,
        mlp_ratio=4.0,
    )
    model = dict(
        model_type="janus", architectures=["JanusForConditionalGeneration"], vision_config=vision
    )
    processor = dict(
        size=dict(height=32, width=32),
        resample=3,
        min_size=14,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        background_color=[127] * 3,
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_vision_grid_and_aligner_metadata_are_preserved(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["num_image_tokens"] == 4
    assert cfg["depth"] == 2
    assert runtime["min_size"] == 14
    assert runtime["outputs"] == [dict(name="image_features", channels=16, stride=16)]


@pytest.mark.parametrize(
    "changes",
    [
        {"use_qk_norm": True},
        {"hidden_act": "gelu_new"},
        {"num_attention_heads": 3},
        {"num_image_tokens": 3},
        {"patch_size": 12},
        {"depth": 0},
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
        {"resample": 2},
        {"do_pad": False},
        {"image_mean": [0.0] * 3},
        {"min_size": 0},
        {"size": dict(height=31, width=32)},
    ],
)
def test_incompatible_image_processing_is_rejected(tmp_path, changes):
    _, processor = _config(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(dict(processor, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"task": "image_generation"},
        {"backend": "trt_rtx"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"quantization": "int8"},
        {"max_sequence_length": 64},
    ],
)
def test_unsupported_requests_fail_before_loading_weights(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "janus", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def test_build_declares_image_decode_limits(tmp_path, monkeypatch):
    import torch
    from safetensors import torch as safetensors_torch

    _config(tmp_path)
    monkeypatch.setattr(
        safetensors_torch,
        "load_file",
        lambda *args, **kwargs: {"model.vision_model.dummy": torch.ones(1)},
    )
    monkeypatch.setattr("families.janus.model.build_engine", lambda *args, **kwargs: b"plan")
    writer = Mock(spec=["set_header", "add_bytes", "add_json"])
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "janus", "image_to_spatial_features", "fp32"
    )

    build(request, writer)

    writer.add_json.assert_any_call(
        "image_input_limits.json",
        {"max_decoded_pixels": 33_554_432, "max_decode_bytes": 536_870_912},
    )
