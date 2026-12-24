# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from families.xcodec.profile import read_tensor, weight_normalized_kernel


def test_rejects_wrong_weight_dtype_shape_and_nonfinite_values():
    for malformed in (
        np.zeros((2, 3), np.float16),
        np.zeros((3, 2), np.float32),
        np.full((2, 3), np.inf, np.float32),
    ):
        with pytest.raises(ValueError, match="kernel"):
            read_tensor({"kernel": malformed}, "kernel", (2, 3))


@pytest.mark.parametrize("axis", [0, 2])
def test_weight_norm_avoids_half_overflow_and_uses_correct_axis(axis):
    direction = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4) * 900
    scale = np.arange(1, direction.shape[axis] + 1, dtype=np.float32)
    shape = [1] * direction.ndim
    shape[axis] = scale.size
    scale = scale.reshape(shape)
    actual = weight_normalized_kernel(scale, direction, axis)
    axes = tuple(i for i in range(direction.ndim) if i != axis)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(actual, axis=axes, keepdims=True), scale, rtol=2e-7)
    assert np.all(actual > 0)


def test_weight_norm_rejects_zero_direction():
    with pytest.raises(ValueError, match="direction"):
        weight_normalized_kernel(np.ones((2, 1, 1)), np.zeros((2, 3, 4)), 0)


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_rejects_unqualified_precision_before_loading_checkpoint(precision):
    from types import SimpleNamespace

    from families.xcodec.model import build

    request = SimpleNamespace(task="audio_codec", backend="trt", precision=precision)
    with pytest.raises(ValueError, match="fp16 or FP32 audio_codec"):
        build(request, None)


def test_rejects_dynamic_kv_before_loading_checkpoint():
    from types import SimpleNamespace

    from families.xcodec.model import build

    request = SimpleNamespace(
        task="audio_codec",
        backend="trt",
        precision="fp32",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(request, None)


def test_hubert_norm_defaults_accept_omissions():
    from families.xcodec.profile import _validate_fields

    expected = {
        "conv_pos_batch_norm": False,
        "do_stable_layer_norm": False,
        "feat_proj_layer_norm": True,
    }
    _validate_fields({}, expected, "semantic_model_config", defaults=expected)


@pytest.mark.parametrize("value", [None, True, 0, 0.0])
def test_hubert_norm_defaults_reject_explicit_unsupported_fields(value):
    from families.xcodec.profile import _validate_fields

    fields = {"conv_pos_batch_norm": False}
    with pytest.raises(ValueError, match="conv_pos_batch_norm"):
        _validate_fields(
            {"conv_pos_batch_norm": value}, fields, "semantic_model_config", defaults=fields
        )


@pytest.mark.parametrize("value", [True, 1.0])
def test_config_integer_does_not_accept_other_json_types(value):
    from families.xcodec.profile import _validate_fields

    with pytest.raises(ValueError, match="feature_size"):
        _validate_fields({"feature_size": value}, {"feature_size": 1}, "preprocessor_config")
