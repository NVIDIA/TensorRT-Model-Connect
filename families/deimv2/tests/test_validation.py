# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.deimv2.tests.test_e2e import _assert_detection_parity


@pytest.mark.parametrize(
    "reference_offsets,native_offsets,scores",
    [
        ([0.0, 0.2], [0.2, 0.0], [0.9, 0.8]),
        ([0.0, 0.5], [0.25, -0.5], [0.9, 0.9]),
    ],
)
def test_detection_matching_uses_all_tolerances(reference_offsets, native_offsets, scores):
    reference = np.array([[offset, 0, 100 + offset, 100] for offset in reference_offsets])
    native = [
        {"box": [offset, 0, 100 + offset, 100], "score": score, "class_id": 1}
        for offset, score in zip(native_offsets, scores, strict=True)
    ]
    _assert_detection_parity(native, reference, np.array(scores), np.array([1, 1]), 0.7)

    native[1]["class_id"] = 2
    with pytest.raises(AssertionError, match="no one-to-one detection match"):
        _assert_detection_parity(native, reference, np.array(scores), np.array([1, 1]), 0.7)
