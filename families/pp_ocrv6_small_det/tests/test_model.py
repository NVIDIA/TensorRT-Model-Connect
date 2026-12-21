# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.pp_ocrv6_small_det.model import _read_config, build
from families.pp_ocrv6_small_det.weights import (
    expected_shapes,
    fold_batch_norm,
    validate_weight_shapes,
)
from tensorrt_model_connect import BuildRequest


def test_duplicate_fields_cannot_hide_an_invalid_topology(tmp_path):
    source = tmp_path / "config.json"
    source.write_text('{"backbone_config":{"num_channels":9,"num_channels":3}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate.*num_channels"):
        _read_config(source)


def test_weight_shapes_detect_wrong_head_and_extra_bias():
    shapes = expected_shapes()
    validate_weight_shapes(shapes)
    with pytest.raises(ValueError, match="unexpected=.*stem1"):
        validate_weight_shapes({**shapes, "model.backbone.encoder.convolution.stem1.bias": (64,)})
    with pytest.raises(ValueError, match="weight shape.*head.conv_final"):
        validate_weight_shapes({**shapes, "head.conv_final.weight": (1, 64, 2, 2)})
    del shapes["head.conv_final.bias"]
    with pytest.raises(ValueError, match="missing=.*head.conv_final.bias"):
        validate_weight_shapes(shapes)


def test_rejects_dynamic_kv_before_accessing_the_checkpoint(tmp_path):
    request = BuildRequest(
        model_dir=tmp_path / "absent",
        output_path=tmp_path / "detector.bundle",
        family="pp_ocrv6_small_det",
        task="image_to_boxes",
        precision="fp32",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="does not support dynamic_kv_cache"):
        build(request, None)


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_rejects_unsupported_reduced_precision_before_loading_weights(tmp_path, precision):
    request = BuildRequest(
        model_dir=tmp_path / "absent",
        output_path=tmp_path / "detector.bundle",
        family="pp_ocrv6_small_det",
        task="image_to_boxes",
        precision=precision,
    )
    with pytest.raises(ValueError, match="supports only fp32"):
        build(request, None)


_FP32_MAX = np.finfo(np.float32).max


@pytest.mark.parametrize(
    "weight,bias,mean,variance",
    [
        (_FP32_MAX, 0.0, 0.0, 0.0),
        (2.0, 0.0, _FP32_MAX, 1.0),
    ],
    ids=["scale-overflow", "shift-overflow"],
)
def test_batch_norm_rejects_unrepresentable_folded_parameters(weight, bias, mean, variance):
    tensors = [np.array([value], dtype=np.float32) for value in (weight, bias, mean, variance)]
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match="batch-normalization coefficients"),
    ):
        fold_batch_norm(*tensors)


def test_batch_norm_folds_cancelling_shift_without_intermediate_overflow():
    tensors = [
        np.array([value], dtype=np.float32) for value in (2.0, _FP32_MAX, _FP32_MAX * 0.75, 1.0)
    ]
    with np.errstate(over="ignore", invalid="ignore"):
        scale, shift = fold_batch_norm(*tensors)
    assert scale.dtype == shift.dtype == np.float32
    assert np.isfinite(shift).all()
    expected_shift = float(tensors[1][0]) - float(tensors[2][0]) * 2.0 / np.sqrt(1.00001)
    assert float(shift[0]) == pytest.approx(expected_shift, rel=1e-7)
