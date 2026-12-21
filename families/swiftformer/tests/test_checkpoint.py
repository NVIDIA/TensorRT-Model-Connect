# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest


@pytest.fixture
def config_files(tmp_path):
    config = {
        "model_type": "swiftformer",
        "architectures": ["SwiftFormerForImageClassification"],
        "num_channels": 3,
        "embed_dims": [48, 56, 112, 220],
        "depths": [3, 3, 6, 4],
        "downsamples": [True] * 4,
        "down_patch_size": 3,
        "down_stride": 2,
        "down_pad": 1,
        "batch_norm_eps": 1e-5,
        "mlp_ratio": 4,
        "hidden_act": "gelu",
        "use_layer_scale": True,
        "id2label": {index: f"class {index}" for index in range(1000)},
    }
    processor = {
        "size": 224,
        "do_resize": True,
        "do_normalize": True,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    for name, payload in (("config.json", config), ("preprocessor_config.json", processor)):
        (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")
    return tmp_path, processor


def test_legacy_processor_defaults_and_label_order(config_files):
    from families.swiftformer.checkpoint import read_metadata

    directory, _ = config_files
    metadata = read_metadata(directory)
    assert metadata["resample"] == 2  # PIL bilinear
    assert metadata["input_image_h"] == metadata["input_image_w"] == 224
    assert metadata["labels"] == [f"class {index}" for index in range(1000)]


@pytest.mark.parametrize(
    "override", [{"resample": 3}, {"do_rescale": False}, {"image_std": [0, 1, 1]}]
)
def test_rejects_unimplemented_processor(config_files, override):
    from families.swiftformer.checkpoint import read_metadata

    directory, processor = config_files
    processor.update(override)
    (directory / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    with pytest.raises(ValueError):
        read_metadata(directory)


def test_batch_norm_fold_matches_unfused_convolution():
    from families.swiftformer.checkpoint import fold_batch_norm

    weights = {
        "conv.weight": np.array([[[[2.0]]], [[[3.0]]]], dtype=np.float32),
        "conv.bias": np.array([5.0, 7.0], dtype=np.float32),
        "norm.weight": np.array([0.1, -4.0], dtype=np.float32),
        "norm.bias": np.array([-9.0, 11.0], dtype=np.float32),
        "norm.running_mean": np.array([13.0, 17.0], dtype=np.float32),
        "norm.running_var": np.array([0.0, 5.0], dtype=np.float32),
    }
    kernel, bias = fold_batch_norm(weights, "conv", "norm")
    x = np.float32(19.0)
    unfused = (
        (weights["conv.weight"].reshape(-1) * x + weights["conv.bias"])
        - weights["norm.running_mean"]
    ) / np.sqrt(weights["norm.running_var"] + 1e-5) * weights["norm.weight"] + weights["norm.bias"]
    np.testing.assert_allclose(kernel.reshape(-1) * x + bias, unfused, rtol=1e-6)


def test_fold_avoids_intermediate_gain_overflow():
    from families.swiftformer.checkpoint import fold_batch_norm

    def f32(value):
        return np.array([value], dtype=np.float32)

    weights = {
        "conv.weight": f32(1e-3).reshape(1, 1, 1, 1),
        "conv.bias": f32(0),
        "norm.weight": f32(1e38),
        "norm.bias": f32(0),
        "norm.running_mean": f32(0),
        "norm.running_var": f32(0),
    }
    # An FP32 reciprocal scaling step overflows although the folded weight fits.
    with np.errstate(over="ignore"):
        old_gain = weights["norm.weight"] / np.sqrt(f32(1e-5))
    assert np.isinf(old_gain).all()
    kernel, bias = fold_batch_norm(weights, "conv", "norm")
    np.testing.assert_allclose(kernel.item(), 1e35 / np.sqrt(1e-5), rtol=1e-6)
    np.testing.assert_array_equal(bias, f32(0))


def test_transformers_default_topology_and_processor(config_files):
    from families.swiftformer.checkpoint import read_metadata

    directory, _ = config_files
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    required = ("model_type", "architectures", "id2label")
    config_path.write_text(json.dumps({name: config[name] for name in required}), encoding="utf-8")
    (directory / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    metadata = read_metadata(directory)
    assert metadata["input_image_h"] == metadata["input_image_w"] == 224
    assert metadata["image_mean"] == metadata["image_std"] == [0.5] * 3


def test_explicit_resize_dictionary_matches_legacy_square_size(config_files):
    from families.swiftformer.checkpoint import read_metadata

    directory, processor = config_files
    expected = read_metadata(directory)
    processor["size"] = {"height": 224, "width": 224}
    (directory / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    assert read_metadata(directory) == expected
