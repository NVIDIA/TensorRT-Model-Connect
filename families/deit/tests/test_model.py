# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.deit.model import build
from tensorrt_model_connect import BuildRequest


@pytest.mark.parametrize(
    "option,value",
    [
        ("precision", "fp16"),
        ("precision", "bf16"),
        ("tensor_parallel_size", 2),
        ("max_batch_size", 2),
        ("backend", "trt_rtx"),
        ("quantization", "fp8"),
    ],
)
def test_unsupported_build_options_fail_before_opening_the_checkpoint(tmp_path, option, value):
    args = dict(
        model_dir=tmp_path / "missing",
        output_path=tmp_path / "model.bundle",
        family="deit",
        task="image_to_class_scores",
        precision="fp32",
    )
    args[option] = value
    with pytest.raises(ValueError, match=option):
        build(BuildRequest(**args), None)
