# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry and preprocessing must agree before TensorRT compilation."""

import json

import numpy as np
import pytest

from families.pixio.model import build, resolve
from tensorrt_model_connect import BuildRequest


def fixture(tmp_path):
    width, size, patch, classes = 32, 32, 16, 8
    config = {"model_type": "pixio", "architectures": ["PixioModel"], "hidden_size": width,
              "image_size": size, "patch_size": patch, "num_attention_heads": 4,
              "num_hidden_layers": 1, "n_cls_tokens": classes, "mlp_ratio": 4}
    processor = {"size": {"height": size, "width": size}, "resample": 3,
                 "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    weights = {"embeddings.cls_token": np.zeros((1, classes, width), np.float32),
        "embeddings.position_embeddings": np.zeros((1, 12, width), np.float32),
        "embeddings.patch_embeddings.projection.weight": np.zeros((width, 3, patch, patch), np.float32),
        "embeddings.patch_embeddings.projection.bias": np.zeros(width, np.float32)}
    for name in ("layernorm", "encoder.layer.0.norm1", "encoder.layer.0.norm2"):
        weights[name + ".weight"] = np.ones(width, np.float32)
        weights[name + ".bias"] = np.zeros(width, np.float32)
    projections = {f"attention.attention.{part}": (width, width) for part in ("query", "key", "value")}
    projections.update({"attention.output.dense": (width, width),
                        "mlp.fc1": (4 * width, width), "mlp.fc2": (width, 4 * width)})
    for name, shape in projections.items():
        weights[f"encoder.layer.0.{name}.weight"] = np.zeros(shape, np.float32)
        weights[f"encoder.layer.0.{name}.bias"] = np.zeros(shape[0], np.float32)
    return config, processor, weights


def test_eight_class_tokens_are_counted_separately_from_the_patch_grid(tmp_path):
    _, _, weights = fixture(tmp_path)
    result = resolve(tmp_path, weights)
    assert result["classes"] == 8 and result["grid"] == 2
    assert result["mean"] == [0.485, 0.456, 0.406]


@pytest.mark.parametrize("key", ["embeddings.cls_token", "embeddings.position_embeddings",
                               "encoder.layer.0.mlp.fc1.weight", "encoder.layer.0.norm1.weight"])
def test_wrong_geometry_is_rejected(tmp_path, key):
    _, _, weights = fixture(tmp_path)
    weights[key] = np.zeros((1,), np.float32)
    with pytest.raises(ValueError, match="must have shape"):
        resolve(tmp_path, weights)


@pytest.mark.parametrize("change", [{"do_center_crop": True}, {"do_resize": False},
    {"do_normalize": False}, {"resample": 2}, {"rescale_factor": 1.0}])
def test_a_different_image_transform_is_not_silently_used(tmp_path, change):
    _, processor, weights = fixture(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({**processor, **change}))
    with pytest.raises(NotImplementedError):
        resolve(tmp_path, weights)


@pytest.mark.parametrize("precision", ["bf16", "fp8", "int8"])
def test_other_precisions_are_refused_before_loading(tmp_path, precision):
    request = BuildRequest(tmp_path, tmp_path / "pixio.bundle", "pixio",
                           "image_to_token_and_pooled_features", precision)
    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        build(request, None)
