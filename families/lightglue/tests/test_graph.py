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


def test_dynamic_profile_accepts_tensorrt_void_set_shape():
    trt = pytest.importorskip("tensorrt")
    builder = Mock()
    profile = builder.create_optimization_profile.return_value
    profile.set_shape.return_value = None
    builder.create_builder_config.return_value.add_optimization_profile.return_value = 0
    builder.create_network.return_value = SimpleNamespace(
        num_inputs=1, get_input=lambda index: SimpleNamespace(name="tokens", shape=(-1, 256))
    )
    builder.build_serialized_network.return_value = b"plan"

    assert _plan(trt, builder, {}, lambda graph: None, dynamic=True) == b"plan"
    profile.set_shape.assert_called_once_with("tokens", (1, 256), (512, 256), (2048, 256))
