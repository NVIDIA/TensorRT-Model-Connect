# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import json

import numpy as np
import pytest


def test_weight_standardization_uses_per_filter_biased_variance():
    module = importlib.import_module("families.bit.checkpoint")
    values = np.array([1.0, 1.0, 1.0, 1.001, -400.0, -400.0, 400.0, 400.0], dtype=np.float32)
    values = values.reshape(2, 1, 2, 2)
    high = values.astype(np.float64)
    axes = (1, 2, 3)
    centered = high - high.mean(axis=axes, keepdims=True)
    expected = (centered / np.sqrt(high.var(axis=axes, keepdims=True) + 1e-8)).astype(np.float32)
    actual = module.standardize(values, 1e-8)
    np.testing.assert_array_equal(actual, expected)
    with np.errstate(over="ignore"):
        narrow_variance = np.square(centered.astype(np.float16)).mean(axis=axes, keepdims=True)
    assert not np.isfinite(narrow_variance).all()


def test_checkpoint_rejects_nonfinite_and_wrong_shape():
    module = importlib.import_module("families.bit.checkpoint")
    weights = module.Weights({"test": np.array([1, np.nan], dtype=np.float32)})
    with pytest.raises(ValueError, match="shape"):
        weights.take("test", (1, 2))
    with pytest.raises(ValueError, match="finite"):
        weights.take("test", (2,))


def test_config_rejects_an_unsupported_padding_mode(tmp_path):
    module = importlib.import_module("families.bit.checkpoint")
    config = {**module.MODEL_CONFIG, "global_padding": "SAME"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(module.PROCESSOR_CONFIG))
    with pytest.raises(ValueError, match="global_padding"):
        module.read_labels(tmp_path)


def test_float32_square_overflow_does_not_corrupt_standardized_weights():
    module = importlib.import_module("families.bit.checkpoint")
    values = np.array([-1e20, 1e20], dtype=np.float32).reshape(1, 2, 1, 1)
    result = module.standardize(values, 1e-8)
    np.testing.assert_array_equal(
        result, np.array([-1.0, 1.0], dtype=np.float32).reshape(values.shape)
    )
    with np.errstate(over="ignore"):
        assert np.isinf(np.square(values)).all()


def test_first_block_projects_preactivated_input(monkeypatch):
    from types import SimpleNamespace

    from families.bit import model

    convolution_calls = []
    trt = SimpleNamespace(ElementWiseOperation=SimpleNamespace(SUM=object()))
    network = SimpleNamespace(
        add_elementwise=lambda left, right, operation: SimpleNamespace(
            get_output=lambda index: (left, right)
        )
    )
    weights = object()

    def convolution(trt_api, graph, value, tensors, name, width, size, stride=1):
        assert trt_api is trt
        assert graph is network
        assert tensors is weights
        convolution_calls.append((name, value, width, size, stride))
        return name

    monkeypatch.setattr(model, "_convolution", convolution)
    monkeypatch.setattr(model, "_norm_relu", lambda api, graph, x, tensors, name: name)
    result = model._block(trt, network, "input", weights, "stage", 512, 2, project=True)

    assert convolution_calls == [
        ("stage.downsample.conv", "stage.norm1", 512, 1, 2),
        ("stage.conv1", "stage.norm1", 128, 1, 1),
        ("stage.conv2", "stage.norm2", 128, 3, 2),
        ("stage.conv3", "stage.norm3", 512, 1, 1),
    ]
    assert result == ("stage.conv3", "stage.downsample.conv")


def test_omitted_checkpoint_fields_use_pinned_transformers_defaults(tmp_path):
    module = importlib.import_module("families.bit.checkpoint")
    labels = {str(index): f"label-{index}" for index in range(module.CLASSES)}
    config = {
        "model_type": "bit",
        "architectures": ["BitForImageClassification"],
        "id2label": labels,
    }
    processor = {
        key: module.PROCESSOR_CONFIG[key]
        for key in ("crop_size", "size", "resample", "image_mean", "image_std")
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    assert module.read_labels(tmp_path) == list(labels.values())

    processor["do_resize"] = None
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    with pytest.raises(ValueError, match="do_resize"):
        module.read_labels(tmp_path)

    del processor["do_resize"]
    del processor["size"]
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    with pytest.raises(ValueError, match="size"):
        module.read_labels(tmp_path)
