# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.sew_d.config import feature_frames, relative_indices, weight_normed_kernel


def test_feature_frames_respects_receptive_field_and_partial_squeeze():
    kernels, strides = (10, 3, 3), (5, 2, 2)
    assert feature_frames(39, kernels, strides) == 0
    assert feature_frames(40, kernels, strides) == 1
    assert feature_frames(80, kernels, strides) == 3


def test_relative_indices_keep_direction_and_saturate():
    indices = relative_indices(600, 256, 512)
    assert indices.dtype == np.int32
    assert indices[0, 0] == 256
    assert indices[0, 127] == 129
    assert indices[129, 0] == 385
    assert indices[0, 129] == 127
    assert indices[511, 0] == 511
    assert indices[599, 0] == 511
    assert indices[0, 599] == 0


def test_weight_norm_accumulates_without_float32_overflow():
    weight = np.full((2, 2, 2), 2e20, dtype=np.float32)
    scale = np.array([[[2.0, 6.0]]], dtype=np.float32)
    np.testing.assert_array_equal(
        weight_normed_kernel(scale, weight),
        np.broadcast_to(np.array([1.0, 3.0], dtype=np.float32), weight.shape),
    )
    weight[:, :, 0] = 0
    with pytest.raises(ValueError, match="zero positional"):
        weight_normed_kernel(scale, weight)


def test_checkpoint_rejects_unknown_tensors(tmp_path, monkeypatch):
    from safetensors.numpy import save_file

    from families.sew_d import config, model

    monkeypatch.setattr(config, "weight_shapes", lambda: {"lm_head.bias": (2,)})
    head = np.array([0, 1], dtype=np.float32)
    checkpoint = tmp_path / "model.safetensors"
    save_file({"lm_head.bias": head}, checkpoint)
    np.testing.assert_array_equal(model._load_weights(tmp_path)["lm_head.bias"], head)
    save_file({"lm_head.bias": head, "unrecognized.tensor": head}, checkpoint)
    with pytest.raises(ValueError, match="unrecognized.tensor"):
        model._load_weights(tmp_path)


def test_preprocessing_uses_reference_defaults_and_rejects_null():
    from families.sew_d.config import _preprocessing

    assert _preprocessing({}) is True
    assert (
        _preprocessing({"sampling_rate": 16000, "feature_size": 1, "do_normalize": False}) is False
    )
    with pytest.raises(ValueError, match="sampling_rate"):
        _preprocessing({"sampling_rate": None})


def test_normalization_epsilons_distinguish_absent_default_from_null():
    from families.sew_d.config import _epsilons

    assert _epsilons({}) == (1e-7, 1e-5)
    assert _epsilons({"layer_norm_eps": 1e-6, "feature_layer_norm_eps": 1e-4}) == (1e-6, 1e-4)
    with pytest.raises(ValueError, match="finite normalization epsilons"):
        _epsilons({"layer_norm_eps": None})
