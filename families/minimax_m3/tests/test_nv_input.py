# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned NVFP4 pre-dispatch recipe, independent dyadic outer-scale fixtures."""

import os
import numpy as np
import pytest
import torch
from cuda.bindings import runtime as cuda

from families.minimax_m3.precision import add_nv_input
from .reference import nv_input_quantize
from .trt_runner import Runner


def fixture():
    multipliers = np.array([2.0**-20, 0.5, 1, 1024], dtype=np.float32)
    values = np.zeros((4, 6144), np.float32)
    values[:, :16] = [
        0,
        0.25,
        0.75,
        1.25,
        1.75,
        2.5,
        3.5,
        5,
        6,
        -0.25,
        -0.75,
        -1.25,
        -1.75,
        -2.5,
        -3.5,
        -5,
    ]
    values[:, -1] = 2688
    values *= multipliers[:, None]
    # Each row has outer scale multiplier, group zero has FP8 scale exactly
    # one, and the final group has scale 448. The expected codes follow the
    # FP4 round-to-even table directly, with no quantizer implementation used.
    expected = np.zeros_like(values)
    expected[:, :16] = [0, 0, 1, 1, 2, 2, 4, 4, 6, 0, -1, -1, -2, -2, -4, -4]
    expected[:, -1] = 2688
    return values, expected, multipliers[:, None]


def test_reference_nv_input_preserves_outer_scale_and_fp4_ties():
    values, expected, outer = fixture()
    encoded, actual_outer = nv_input_quantize(torch.from_numpy(values))
    np.testing.assert_array_equal(encoded.numpy(), expected)
    np.testing.assert_array_equal(actual_outer.numpy(), outer)


@pytest.mark.gpu
def test_native_nv_input_preserves_outer_scale_and_fp4_ties():
    status, count = cuda.cudaGetDeviceCount()
    if int(status) != 0 or count == 0:
        pytest.skip("NVFP4 pre-dispatch requires a CUDA GPU")
    if not os.environ.get("TRTMC_RUNTIME_ROOT"):
        pytest.skip("NVFP4 pre-dispatch requires a native precision module")

    def definition(graph):
        encoded, outer = add_nv_input(graph.net, graph.input("hidden", (-1, 6144)))
        return {"encoded": encoded, "outer": outer}

    values, expected, outer = fixture()
    result = Runner(definition)(hidden=values)
    np.testing.assert_array_equal(result["encoded"], expected)
    np.testing.assert_array_equal(result["outer"], np.broadcast_to(outer, values.shape))
