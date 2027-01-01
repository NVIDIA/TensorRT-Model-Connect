# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Work-precision checks of the VideoPrism graphs (network definitions, no engine build)."""

import numpy as np
import pytest
import tensorrt as trt

from families.videoprism import contract as c
from families.videoprism import graph


@pytest.fixture
def random_weights(monkeypatch):
    rng = np.random.default_rng(0)

    def weight(self, name, shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    monkeypatch.setattr(graph.Graph, "weight", weight)


def _network(populate, dtype):
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    populate(graph.Graph(network, None, dtype))
    return builder, network


@pytest.mark.parametrize("populate", [graph.video_encoder, graph.text_encoder])
def test_fp16_graph_keeps_fp32_io_and_runs_matmuls_in_fp16(random_weights, populate):
    _builder, network = _network(populate, np.float16)
    inputs = {
        network.get_input(i).name: network.get_input(i).dtype for i in range(network.num_inputs)
    }
    outputs = [network.get_output(i) for i in range(network.num_outputs)]
    expected = (
        {"pixels": trt.float32}
        if populate is graph.video_encoder
        else {
            "ids": trt.int32,
            "padding": trt.float32,
        }
    )
    assert inputs == expected
    assert [(o.name, o.dtype) for o in outputs] == [("embedding", trt.float32)]
    matmuls = [
        network.get_layer(i)
        for i in range(network.num_layers)
        if network.get_layer(i).type == trt.LayerType.MATRIX_MULTIPLY
    ]
    assert matmuls
    assert all(layer.get_output(0).dtype == trt.float16 for layer in matmuls)
    norms = [
        network.get_layer(i)
        for i in range(network.num_layers)
        if network.get_layer(i).type == trt.LayerType.NORMALIZATION
    ]
    assert norms and all(layer.get_output(0).dtype == trt.float32 for layer in norms)


def test_fp32_graph_has_no_fp16_tensor(random_weights):
    _builder, network = _network(graph.text_encoder, np.float32)
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        for j in range(layer.num_outputs):
            assert layer.get_output(j).dtype != trt.float16


def test_fp16_text_mask_leaves_scores_finite():
    # A fully padded query masks every key of its first row: the masked scores must
    # stay finite in fp16 (an infinite row gives NaN) and get zero softmax weight.
    masked = np.float16(graph.FP16_MASK) + np.float16(-c.SOFTCAP)
    assert np.isfinite(masked)
    assert np.exp(np.float32(masked) - np.float32(c.SOFTCAP)) == 0
