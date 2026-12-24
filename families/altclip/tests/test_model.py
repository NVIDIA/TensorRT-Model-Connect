# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from families.altclip import model as altclip
from families.altclip.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = {
        "hidden_act": "quick_gelu",
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "num_hidden_layers": 24,
        "intermediate_size": 4096,
        "image_size": 224,
        "patch_size": 14,
        "use_head": True,
        "num_queries": 1,
        "layer_norm_eps": 1e-5,
    }
    model = {
        "model_type": "altclip",
        "architectures": ["AltCLIPModel"],
        "vision_config": vision,
        "projection_dim": 768,
    }
    processor = {
        "crop_size": {"height": 224, "width": 224},
        "size": {"shortest_edge": 224},
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_output_width_follows_visual_projection(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["hidden_size"] == 1024
    assert cfg["projection_dim"] == runtime["hidden_size"] == 768
    assert runtime["input_image_h"] == runtime["input_image_w"] == runtime["shortest_edge"] == 224


@pytest.mark.parametrize(
    "changes",
    [
        {"is_decoder": True},
        {"image_size": 225},
        {"hidden_act": "gelu"},
        {"layer_norm_eps": 0},
        {"num_attention_heads": 3},
    ],
)
def test_incompatible_vision_semantics_are_rejected(tmp_path, changes):
    model, _ = _config(tmp_path)
    model["vision_config"].update(changes)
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
        {"quantization": "nvfp4"},
        {"dynamic_kv_cache": True},
        {"image_height": 384},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "altclip", "image_to_embedding", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def test_build_writes_image_decode_limits(tmp_path, monkeypatch):
    _config(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=lambda *args, **kwargs: {}))
    monkeypatch.setattr(altclip, "build_engine", lambda *args, **kwargs: b"test-plan")
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "altclip", "image_to_embedding", "fp32"
    )
    writer = Mock(spec=["set_header", "add_bytes", "add_json"])

    build(request, writer)

    writer.add_json.assert_any_call(
        "image_input_limits.json",
        {"max_decoded_pixels": 16_000_000, "max_decode_bytes": 536_870_912},
    )
