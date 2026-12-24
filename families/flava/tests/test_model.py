# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.flava.model import build, build_engine, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = {
        "hidden_act": "gelu",
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "intermediate_size": 3072,
        "image_size": 224,
        "patch_size": 16,
        "use_head": True,
        "num_queries": 1,
        "layer_norm_eps": 1e-12,
    }
    model = {
        "model_type": "flava",
        "architectures": ["FlavaForPreTraining"],
        "image_config": vision,
        "projection_dim": 768,
    }
    processor = {
        "crop_size": 224,
        "size": 224,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_output_width_follows_visual_projection(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["hidden_size"] == 768
    assert cfg["projection_dim"] == runtime["hidden_size"] == 768
    assert runtime["input_image_h"] == runtime["input_image_w"] == runtime["shortest_edge"] == 224


@pytest.mark.parametrize(
    "changes",
    [
        {"is_decoder": True},
        {"image_size": 225},
        {"hidden_act": "quick_gelu"},
        {"layer_norm_eps": 0},
        {"num_attention_heads": 5},
    ],
)
def test_incompatible_vision_semantics_are_rejected(tmp_path, changes):
    model, _ = _config(tmp_path)
    model["image_config"].update(changes)
    (tmp_path / "config.json").write_text(json.dumps(model))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes", [{"resample": 2}, {"do_center_crop": False}, {"image_std": [0, 1, 1]}]
)
def test_incompatible_processor_semantics_are_rejected(tmp_path, changes):
    _, processor = _config(tmp_path)
    processor.update(changes)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"backend": "trt_rtx"},
        {"task": "image_to_pooled_features"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"quantization": "nvfp4", "precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"image_height": 384},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "flava", "image_to_embedding", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def test_engine_precision_must_be_fp16_or_fp32():
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build_engine({}, {}, precision="bf16")
