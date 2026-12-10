# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.depth_pro.model import _validate_config


def _model_config():
    tower = {
        "model_type": "dinov2",
        "hidden_size": 1024,
        "image_size": 384,
        "patch_size": 16,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "use_mask_token": False,
    }
    return {
        "model_type": "depth_pro",
        "use_fov_model": True,
        "patch_model_config": tower.copy(),
        "fov_model_config": tower.copy(),
        "image_model_config": tower.copy(),
    }


def test_pinned_tower_profile_with_reference_defaults():
    _validate_config(_model_config(), {})


@pytest.mark.parametrize("field", ["num_attention_heads", "num_hidden_layers", "model_type"])
def test_missing_tower_shape_field_is_rejected(field):
    config = _model_config()
    del config["patch_model_config"][field]
    with pytest.raises(ValueError, match=field):
        _validate_config(config, {})


def test_missing_fov_flag_is_rejected():
    config = _model_config()
    del config["use_fov_model"]
    with pytest.raises(ValueError, match="use_fov_model"):
        _validate_config(config, {})


@pytest.mark.parametrize(
    ("name", "value"),
    [("qkv_bias", 1), ("mlp_ratio", 4.0), ("num_attention_heads", 16.0)],
)
def test_tower_dimension_and_flags_use_their_declared_types(name, value):
    config = _model_config()
    config["fov_model_config"][name] = value
    with pytest.raises(ValueError, match=name):
        _validate_config(config, {})


def test_overlap_ratio_rejects_false_as_numeric_zero():
    config = _model_config()
    config["scaled_images_overlap_ratios"] = [False, 0.5, 0.25]
    with pytest.raises(ValueError, match="scaled_images_overlap_ratios"):
        _validate_config(config, {})


@pytest.mark.parametrize("field", ["use_fov_model", "num_attention_heads", "do_resize"])
def test_bundle_build_rejects_duplicate_json_keys(tmp_path, field):
    import json

    from families.depth_pro.model import build
    from tensorrt_model_connect.build import BuildRequest

    config = json.dumps(_model_config())
    processor = "{}"
    if field == "use_fov_model":
        config = config.replace(
            '"use_fov_model": true', '"use_fov_model": false, "use_fov_model": true'
        )
    elif field == "num_attention_heads":
        config = config.replace(
            '"num_attention_heads": 16', '"num_attention_heads": 12, "num_attention_heads": 16', 1
        )
    else:
        processor = '{"do_resize": false, "do_resize": true}'
    (tmp_path / "config.json").write_text(config, encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text(processor, encoding="utf-8")
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "depth_pro", "image_to_metric_geometry", "fp32"
    )
    with pytest.raises(ValueError, match=f"Duplicate DepthPro configuration key: {field}"):
        build(request, None)
