# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.ovis2.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = dict(
        hidden_act="silu",
        hidden_stride=2,
        tokenize_function="softmax",
        hidden_size=1024,
        num_attention_heads=8,
        num_hidden_layers=24,
        intermediate_size=2816,
        patch_size=14,
        image_size=448,
        vocab_size=65536,
        num_visual_indicator_tokens=5,
        rms_norm_eps=1e-5,
    )
    model = dict(
        model_type="ovis2",
        architectures=["Ovis2ForConditionalGeneration"],
        vision_config=vision,
        hidden_size=896,
        text_config=dict(hidden_size=896),
    )
    processor = dict(
        size=dict(height=448, width=448),
        resample=3,
        crop_to_patches=True,
        min_patches=1,
        max_patches=12,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_complete_visual_tokenizer_contract(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["vocab_size"] - cfg["num_visual_indicator_tokens"] == 65531
    assert runtime["outputs"] == [dict(name="image_features", channels=896, stride=28)]


@pytest.mark.parametrize(
    "changes",
    [
        {"qkv_bias": True},
        {"mlp_bias": True},
        {"hidden_stride": 1},
        {"tokenize_function": "gumbel_argmax"},
        {"image_size": 447},
        {"num_attention_heads": 3},
        {"rms_norm_eps": 0},
        {"vocab_size": 5},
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
        {"crop_to_patches": False},
        {"max_patches": 1},
        {"resample": 2},
        {"do_normalize": False},
        {"image_std": [1, 1, 1]},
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
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "ovis2.bundle", "ovis2", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
