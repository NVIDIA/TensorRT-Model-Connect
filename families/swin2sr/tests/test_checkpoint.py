# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.swin2sr.config import _matches, _read_object
from families.swin2sr.weights import _shapes, validate_weights


def test_checkpoint_metadata_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"window_size": 8, "window_size": 8}')
    with pytest.raises(ValueError, match="duplicate"):
        _read_object(path)


@pytest.mark.parametrize(("actual", "expected"), [(True, 1), (8.0, 8), ([6.0], [6])])
def test_checkpoint_metadata_rejects_numeric_coercion(actual, expected):
    assert not _matches(actual, expected)


@pytest.mark.parametrize("defect", ["missing", "extra", "shape", "dtype", "nonfinite"])
def test_weights_reject_invalid_checkpoint_before_graph_creation(defect):
    zero = np.float32(0)
    weights = {name: np.broadcast_to(zero, shape) for name, shape in _shapes().items()}
    name = "swin2sr.first_convolution.bias"
    if defect == "missing":
        del weights[name]
    elif defect == "extra":
        weights["unexpected.weight"] = np.zeros(1, np.float32)
    elif defect == "shape":
        weights[name] = np.zeros(179, np.float32)
    elif defect == "dtype":
        weights[name] = weights[name].astype(np.float16)
    else:
        weights[name] = np.full_like(weights[name], np.inf)
    with pytest.raises(ValueError, match="swin2sr"):
        validate_weights(weights)
