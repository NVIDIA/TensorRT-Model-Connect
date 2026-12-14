# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.trt
def test_clip_patch_projection_accepts_missing_bias():
    import numpy as np
    import tensorrt as trt

    from families.kandinsky.graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input("pixels", trt.float32, (1, 3, 4, 4))
    graph = Graph(network, {"patch.weight": np.ones((8, 3, 2, 2), dtype=np.float32)})
    tokens = graph.conv(pixels, "patch", stride=2)
    assert tuple(tokens.shape) == (1, 8, 2, 2)
