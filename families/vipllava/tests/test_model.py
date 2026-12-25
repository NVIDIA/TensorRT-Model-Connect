# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.vipllava.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = dict(
        model_type="clip_vision_model",
        hidden_size=1024,
        num_attention_heads=16,
        num_hidden_layers=24,
        intermediate_size=4096,
        image_size=336,
        patch_size=14,
    )
    model = dict(
        model_type="vipllava",
        architectures=["VipLlavaForConditionalGeneration"],
        vision_config=vision,
        text_config=dict(model_type="llama"),
        vision_feature_layer=-2,
        projector_layernorm=False,
    )
    processor = dict(
        size=dict(shortest_edge=336),
        crop_size=dict(height=336, width=336),
        resample=3,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_legacy_metadata_uses_the_reference_five_taps_and_projector_norm(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["tap_states"] == [23, 20, 17, 14, 6]
    assert cfg["layer_norm_eps"] == cfg["projector_layernorm_eps"] == 1e-5
    assert runtime["outputs"] == [dict(name="image_features", channels=4096, stride=14)]


@pytest.mark.parametrize(
    "changes",
    [
        {"vision_feature_layers": [-26]},
        {"vision_feature_layers": [-2, -2]},
        {"vision_feature_layers": 6},
        {"projector_hidden_act": "silu"},
        {"projector_layernorm_eps": 0},
    ],
)
def test_incompatible_projector_and_taps_are_rejected(tmp_path, changes):
    model, _ = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(model, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"resample": 2},
        {"do_normalize": False},
        {"crop_size": dict(height=224, width=224)},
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
        {"precision": "int8"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"task": "image_to_text"},
        {"quantization": "fp8"},
        {"quantization": "nvfp4", "precision": "fp16"},
        {"max_sequence_length": 64},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "vision.bundle", "vipllava", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
