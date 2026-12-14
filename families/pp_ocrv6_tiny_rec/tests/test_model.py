# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.pp_ocrv6_tiny_rec.model import batch_norm_affine


def test_batch_norm_amplification_stays_in_fp32():
    scale, shift = batch_norm_affine(
        np.array([512], dtype=np.float32),
        np.array([0], dtype=np.float32),
        np.array([4], dtype=np.float32),
        np.array([0], dtype=np.float32),
    )
    assert scale.dtype == shift.dtype == np.float32
    assert scale[0] > np.finfo(np.float16).max
    assert shift[0] == pytest.approx(-4 * scale[0])
    assert np.isfinite(shift[0])


def test_invalid_batch_norm_variance_is_rejected():
    with pytest.raises(ValueError, match="variance"):
        batch_norm_affine(
            np.ones(1, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            np.array([-1], dtype=np.float32),
        )
