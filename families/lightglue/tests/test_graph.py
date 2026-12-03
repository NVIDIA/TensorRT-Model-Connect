# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from families.lightglue.model import _plan


def test_numpy_constant_lives_through_serialization():
    trt = pytest.importorskip("tensorrt")
    builder = Mock()
    references = []

    def add_constant(shape, values):
        assert shape == (3,)
        assert values.dtype == np.int32
        references.append(weakref.ref(values))
        return Mock()

    builder.create_network.return_value = SimpleNamespace(add_constant=add_constant)

    def serialize(network, config):
        assert len(references) == 1
        captured = references[0]()
        assert captured is not None
        np.testing.assert_array_equal(captured, [1, 0, 2])
        return b"plan"

    builder.build_serialized_network.side_effect = serialize
    assert (
        _plan(trt, builder, {}, lambda graph: graph.constant(np.array([1, 0, 2]), np.int32))
        == b"plan"
    )
