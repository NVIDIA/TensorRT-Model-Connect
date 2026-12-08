# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.deit import config


@pytest.fixture
def checkpoint(tmp_path):
    metadata = {
        "model_type": "deit",
        "architectures": ["DeiTForImageClassificationWithTeacher"],
        "image_size": 384,
        "patch_size": 16,
        "num_channels": 3,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "intermediate_size": 3072,
        "layer_norm_eps": 1e-12,
        "hidden_act": "gelu",
        "id2label": {"1": "second", "0": "first"},
    }
    processor = {
        "do_resize": True,
        "do_center_crop": True,
        "do_normalize": True,
        "size": 438,
        "crop_size": 384,
        "resample": 3,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    return tmp_path, metadata, processor


def _resolve(checkpoint):
    root, metadata, processor = checkpoint
    (root / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return config.resolve(root)


def test_checkpoint_geometry_and_ordered_labels(checkpoint):
    cfg = _resolve(checkpoint)
    assert cfg.image_size == 384
    assert cfg.resize_size == 438
    assert cfg.grid == 24
    assert cfg.head_dim == 64
    assert cfg.labels == ["first", "second"]
    assert cfg.epsilon == pytest.approx(1e-12)


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("crop_size", 224, "crop"),
        ("size", 383, "resize"),
        ("size", {"height": 438, "width": 440}, "square"),
        ("do_center_crop", False, "center crop"),
        ("resample", 2, "bicubic"),
        ("image_std", [0.229, 0.0, 0.225], "image_std"),
        ("image_mean", [0.485, float("nan"), 0.406], "image_mean"),
    ],
)
def test_rejects_preprocessor_changes_that_alter_reference_pixels(checkpoint, key, value, match):
    checkpoint[2][key] = value
    with pytest.raises(ValueError, match=match):
        _resolve(checkpoint)


def test_rejects_nondistilled_classifier(checkpoint):
    checkpoint[1]["architectures"] = ["DeiTForImageClassification"]
    with pytest.raises(ValueError, match="WithTeacher"):
        _resolve(checkpoint)


@pytest.mark.parametrize("value", [1e-50, 1e40, "1e-12", True])
def test_epsilon_must_be_numeric_and_positive_in_float32(checkpoint, value):
    checkpoint[1]["layer_norm_eps"] = value
    with pytest.raises(ValueError, match="layer_norm_eps"):
        _resolve(checkpoint)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("image_mean", [1e40, 0.456, 0.406]),
        ("image_std", [1e-50, 0.224, 0.225]),
        ("image_std", [1e40, 0.224, 0.225]),
        ("image_std", [1e-40, 0.224, 0.225]),
    ],
)
def test_rejects_float32_preprocess_overflow_or_underflow(checkpoint, key, value):
    checkpoint[2][key] = value
    with pytest.raises(ValueError, match=key):
        _resolve(checkpoint)


def test_reference_defaults_are_supported(checkpoint):
    for field in ("hidden_act", "num_channels", "layer_norm_eps"):
        del checkpoint[1][field]
    cfg = _resolve(checkpoint)
    assert cfg.epsilon == pytest.approx(1e-12)


@pytest.mark.parametrize(
    ("filename", "key", "value"),
    [
        ("config.json", "image_size", "224"),
        ("preprocessor_config.json", "size", "456"),
        ("config.json", "0", '"ambiguous"'),
    ],
)
def test_rejects_duplicate_checkpoint_keys(checkpoint, filename, key, value):
    _resolve(checkpoint)
    path = checkpoint[0] / filename
    data = path.read_text(encoding="utf-8")
    data = data.replace(f'"{key}":', f'"{key}": {value}, "{key}":', 1)
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        config.resolve(checkpoint[0])
