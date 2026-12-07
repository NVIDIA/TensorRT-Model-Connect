# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.lightglue.config import read_config
from families.lightglue.model import build
from tensorrt_model_connect import BuildRequest


def write_config(directory, **overrides):
    config = {"model_type": "lightglue", "keypoint_detector_config": {"model_type": "superpoint"}}
    config.update(overrides)
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "preprocessor_config.json").write_text("{}")


def test_checkpoint_defaults(tmp_path):
    write_config(tmp_path)
    config = read_config(tmp_path)
    assert (config.height, config.width) == (480, 640)
    assert config.keypoint_threshold == 0.005
    assert config.depth_confidence == 0.95
    assert config.width_confidence == 0.99
    assert config.filter_threshold == 0.1


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_hidden_layers": True},
        {"num_hidden_layers": 9.0},
        {"head_dim": 32},
        {"depth_confidence": None},
        {"filter_threshold": float("nan")},
        {"width_confidence": 1.0 - 1e-10},
        {"filter_threshold": 1e-100},
        {"trust_remote_code": True},
        {"keypoint_detector_config": {"model_type": "disk"}},
        {"keypoint_detector_config": {"encoder_hidden_sizes": [64.0, 64, 128, 128]}},
    ],
)
def test_rejects_unsupported_checkpoint_values(tmp_path, overrides):
    write_config(tmp_path, **overrides)
    with pytest.raises(ValueError):
        read_config(tmp_path)


def test_duplicate_keys_are_rejected(tmp_path):
    write_config(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text('{"do_resize": false, "do_resize": true}')
    with pytest.raises(ValueError, match="Duplicate"):
        read_config(tmp_path)


def test_cache_build_rejected_before_reading_checkpoint(tmp_path):
    request = BuildRequest(
        tmp_path / "unavailable",
        tmp_path / "output.bundle",
        "lightglue",
        "images_to_keypoint_matches",
        "fp32",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="lightglue does not support dynamic_kv_cache"):
        build(request, None)
