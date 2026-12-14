# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the printed-word OCR comparison independently of a GPU."""

import pytest

from .test_e2e import _CASES, _NAME, _assert_generation


@pytest.mark.parametrize(
    "native_text, matches",
    [
        ("tensor", True),
        (" TENSOR\n", True),
        ("tengara", False),
        ("tensors", False),
        ("tensor.", False),
        ("tensor extra", False),
        ("ten sor", False),
        ("", False),
    ],
)
def test_ocr_word_comparison(native_text, matches):
    case = _CASES[f"{_NAME}-ocr"]
    actual = {"token_ids": [44572, 248046], "text": native_text}
    expected = {"reference_ids": [15167, 248046], "reference_text": " tensor"}
    if matches:
        _assert_generation(actual, expected, case)
    else:
        with pytest.raises(AssertionError):
            _assert_generation(actual, expected, case)
