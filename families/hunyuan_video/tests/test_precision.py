# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""bf16 builds run linear layers and VAE convolutions in bf16 and keep fp32 results."""

import numpy as np
import pytest
import tensorrt as trt

from families.hunyuan_video.graph import Graph
from families.hunyuan_video.vae import conv


def _network():
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    return builder, builder.create_network(flag)


def _layers(network, kind):
    layers = (network.get_layer(i) for i in range(network.num_layers))
    return [layer for layer in layers if layer.type == kind]


@pytest.mark.parametrize("gemm", [trt.bfloat16, trt.float32])
def test_linear_product_type_and_fp32_result(gemm):
    _builder, network = _network()
    weights = {"p.weight": np.ones((3, 4), np.float32), "p.bias": np.zeros(3, np.float32)}
    graph = Graph(network, weights, gemm)
    y = graph.linear(network.add_input("x", trt.float32, (1, 2, 4)), "p")
    assert y.dtype == trt.float32
    (product,) = _layers(network, trt.LayerType.MATRIX_MULTIPLY)
    assert [product.get_input(i).dtype for i in range(2)] == [gemm, gemm]
    assert bool(_layers(network, trt.LayerType.CAST)) == (gemm == trt.bfloat16)


@pytest.mark.parametrize("gemm", [trt.bfloat16, trt.float32])
def test_vae_convolution_type_and_fp32_result(gemm):
    _builder, network = _network()
    weights = {"c.weight": np.ones((2, 2, 3, 3, 3), np.float32), "c.bias": np.zeros(2, np.float32)}
    graph = Graph(network, weights, gemm)
    y = conv(graph, network.add_input("x", trt.float32, (1, 2, 2, 4, 4)), "c")
    assert y.dtype == trt.float32
    (layer,) = _layers(network, trt.LayerType.CONVOLUTION)
    assert layer.get_input(0).dtype == gemm


def test_other_product_types_are_rejected():
    _builder, network = _network()
    with pytest.raises(ValueError):
        Graph(network, {}, trt.float16)
