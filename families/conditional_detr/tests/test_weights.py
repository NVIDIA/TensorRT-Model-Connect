# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from families.conditional_detr.weights import _read_archive


class HeaderOnly:
    def __init__(self, archive):
        self.archive = archive

    def __getattr__(self, name):
        return getattr(self.archive, name)

    def get_tensor(self, name):
        raise AssertionError(f"Tensor {name} was materialized before the header was validated")


@pytest.mark.parametrize(
    ("extra", "shape", "dtype"),
    [
        ({"extra": np.zeros(1, np.float32)}, (2,), np.float32),
        ({}, (1,), np.float32),
        ({}, (2,), np.float16),
    ],
)
def test_archive_rejects_invalid_headers_before_loading(tmp_path, extra, shape, dtype):
    path = tmp_path / "model.safetensors"
    save_file({"first": np.ones(2, np.float32), "last": np.zeros(shape, dtype), **extra}, path)
    with safe_open(path, framework="np") as archive:
        with pytest.raises(ValueError, match="tensors differ|Expected FP32"):
            _read_archive(HeaderOnly(archive), {"first": (2,), "last": (2,)})


def test_archive_loads_a_matching_fp32_tensor(tmp_path):
    path = tmp_path / "model.safetensors"
    data = np.array([1.0, 2.0], dtype=np.float32)
    save_file({"values": data}, path)
    with safe_open(path, framework="np") as archive:
        assert np.array_equal(_read_archive(archive, {"values": (2,)})["values"], data)


@pytest.mark.parametrize(
    ("gamma", "beta", "mean", "variance"),
    [(1e38, 0.0, 0.0, 0.0), (1e38, 3e38, -3.0, 1.0)],
)
def test_batch_norm_rejects_overflow_of_finite_inputs(gamma, beta, mean, variance):
    from families.conditional_detr.weights import batch_norm_affine

    inputs = tuple(np.array([value], dtype=np.float32) for value in (gamma, beta, mean, variance))
    with pytest.raises(ValueError, match="float32 range"):
        batch_norm_affine(*inputs)
