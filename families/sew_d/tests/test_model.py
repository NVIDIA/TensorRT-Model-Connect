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
