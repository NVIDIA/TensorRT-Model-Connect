# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.kosmos2_5.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = dict(
        model_type="kosmos_2_5_vision_model",
        dense_act_fn="gelu_new",
        max_num_patches=4096,
        patch_embed_hidden_size=768,
        hidden_size=1536,
        num_attention_heads=24,
        num_hidden_layers=18,
        intermediate_size=3968,
        head_dim=64,
        layer_norm_eps=1e-6,
    )
    model = dict(
        model_type="kosmos-2.5",
        architectures=["Kosmos2_5ForConditionalGeneration"],
        vision_config=vision,
    )
    processor = dict(image_processor_type="Kosmos2_5ImageProcessor")
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_default_document_grid_and_position_vocabulary(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["max_num_patches"] == 4096
    assert cfg["num_hidden_layers"] == 18
    assert runtime["input_image_h"] == 1024
    assert runtime["outputs"] == [dict(name="document_features", channels=1536, stride=16)]


@pytest.mark.parametrize(
    "changes",
    [
        {"dense_act_fn": "gelu"},
        {"max_num_patches": 2048},
        {"patch_embed_hidden_size": 512},
        {"head_dim": 96},
        {"layer_norm_eps": 0},
        {"is_decoder": True},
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
        {"do_normalize": False},
        {"do_convert_rgb": False},
        {"max_patches": 2048},
        {"patch_size": dict(height=8, width=8)},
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
        tmp_path, tmp_path / "vision.bundle", "kosmos2_5", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
