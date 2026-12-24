# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.fsmt.config import Config
from families.fsmt.weights import weight_shapes
from tools.variant_coverage import covers_variant


def _check_plans(precision):
    import tensorrt as trt

    from families.fsmt.graph import build_decoder, build_encoder

    config = Config(16, 1, 1, 2, 2, 32, 32, 16, 24, 24, 8, 8, 1)
    rng = np.random.default_rng(0)
    weights = {
        name: rng.normal(0, 0.1, shape).astype(np.float32)
        for name, shape in weight_shapes(config).items()
    }
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    for plan in (
        build_encoder(config, weights, False, precision),
        build_decoder(config, weights, False, precision),
    ):
        engine = runtime.deserialize_cuda_engine(plan)
        names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
        assert {engine.get_tensor_dtype(name) for name in names} <= {trt.float32, trt.int32}


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_fp16_plans_keep_fp32_io():
    _check_plans("fp16")


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_fp32_plans():
    _check_plans("fp32")
