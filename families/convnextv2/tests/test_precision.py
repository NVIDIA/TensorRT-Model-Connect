# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.convnextv2 import graph, model


def test_other_precisions_are_refused():
    with pytest.raises(ValueError, match="fp16 or fp32"):
        model._build_engine({}, False, precision="bf16")


def test_fp16_constant_beyond_the_fp16_range_fails_the_build():
    import tensorrt as trt

    assert graph.host_array(np.float32([1.5]), trt.float16).dtype == np.float16
    with pytest.raises(ValueError, match="overflows float16"):
        graph.host_array(np.float32([70000.0]), trt.float16)
