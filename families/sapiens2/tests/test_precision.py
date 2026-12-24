# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU parity of small fp16 and FP32 Sapiens2 engines against Transformers."""

import math

import pytest

from families.sapiens2.tests.math_check import check_stages
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]

# Added to one class-token channel: the residual stream then holds 1e5, above the fp16
# maximum (65504). The fp16 engine keeps the stream in FP32, so every stage stays finite.
_LARGE_RESIDUAL = 1.0e5


@covers_variant(precision="fp32")
def test_fp32_stages_match_transformers():
    assert check_stages("fp32") == {}


@covers_variant(precision="fp16")
@pytest.mark.parametrize("offset", [0.0, _LARGE_RESIDUAL], ids=["plain", "large_residual"])
def test_fp16_stages_match_transformers(offset):
    errors = check_stages("fp16", offset)
    print(errors)
    assert errors and all(math.isfinite(value) for value in errors.values())
    assert max(errors.values()) < 1e-2, errors
