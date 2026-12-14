# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.mobilevitv2.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "mobilevitv2",
        "architectures": ["MobileViTv2ForImageClassification"],
        "image_size": 256,
    }
    processor = {
        "crop_size": {"height": 256, "width": 256},
        "size": {"shortest_edge": 288},
        "do_flip_channel_order": True,
        "resample": 2,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return cfg, processor


def test_processor_and_attention_defaults_match_checkpoint(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["n_attn_blocks"] == [2, 4, 3]
    assert runtime["shortest_edge"] == 288
    assert runtime["input_image_h"] == runtime["input_image_w"] == 256
    assert runtime["image_mean"] == [0, 0, 0]
    assert runtime["image_std"] == [1, 1, 1]


@pytest.mark.parametrize(
    "changes",
    [
        {"output_stride": 16},
        {"patch_size": 3},
        {"hidden_act": "gelu"},
        {"image_size": 250},
        {"layer_norm_eps": -1},
    ],
)
def test_unsupported_graph_semantics_are_rejected(tmp_path, changes):
    cfg, _ = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes", [{"do_flip_channel_order": False}, {"resample": 3}, {"do_normalize": True}]
)
def test_processor_semantics_are_not_silently_changed(tmp_path, changes):
    _, processor = _config(tmp_path)
    processor.update(changes)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    with pytest.raises(NotImplementedError):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"backend": "trt_rtx"},
        {"task": "image_to_token_features"},
        {"quantization": "fp8"},
        {"max_batch_size": 2},
        {"dynamic_kv_cache": True},
        {"max_sequence_length": 32},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "mobilevitv2", "image_to_class_scores", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
