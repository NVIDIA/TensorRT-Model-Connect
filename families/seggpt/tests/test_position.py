# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.seggpt.position import position_embeddings, relative_position


def test_relative_position_preserves_query_minus_key_direction():
    table = np.arange(7, dtype=np.float32)[:, None]
    actual = relative_position(table, 4)
    np.testing.assert_array_equal(actual[0, :, 0], [3, 2, 1, 0])
    np.testing.assert_array_equal(actual[3, :, 0], [6, 5, 4, 3])


def test_position_skips_cls_and_matches_torch_bicubic():
    torch = pytest.importorskip("torch")
    grid = 14
    values = np.random.default_rng(532).normal(size=(1, grid**2 + 1, 8)).astype(np.float32)
    values[0, 0] = 1e5
    actual = position_embeddings(values, grid, 56, 28)
    source = torch.from_numpy(values[:, 1:].reshape(1, grid, grid, 8)).permute(0, 3, 1, 2)
    expected = torch.nn.functional.interpolate(
        source, size=(56, 28), mode="bicubic", align_corners=False
    )
    np.testing.assert_allclose(actual, expected.permute(0, 2, 3, 1).numpy(), rtol=1e-5, atol=2e-6)


def test_bicubic_preserves_small_row_after_opposing_values_cancel():
    # The center combines both rows after the large opposing values cancel.
    table = np.array([0, 2**26, -(2**26), 1, 1], dtype=np.float32).reshape(1, 5, 1)
    assert position_embeddings(table, 2, 3, 3)[0, 1, 1, 0] == 0.5
