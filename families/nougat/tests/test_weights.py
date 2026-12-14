# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.nougat.weights import validate_header


@pytest.mark.parametrize(("shape", "dtype"), [([4], "F32"), ([2, 2], "F16")])
def test_rejects_invalid_dimensions_or_precision_from_the_header(shape, dtype):
    tensor_view = SimpleNamespace(get_shape=lambda: shape, get_dtype=lambda: dtype)
    checkpoint = SimpleNamespace(keys=lambda: ["matrix"], get_slice=lambda name: tensor_view)
    with pytest.raises(ValueError, match=r"matrix must store F32 with shape \(2, 2\)"):
        validate_header(checkpoint, {"matrix": (2, 2)})
