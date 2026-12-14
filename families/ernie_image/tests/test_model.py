# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.ernie_image.model import build


def test_rejects_unsupported_profiles(tmp_path):
    for kwargs, match in (
        ({"precision": "fp16"}, "FP32"),
        ({"image_height": 128}, "64x64"),
        ({"max_sequence_length": 64}, "128"),
    ):
        values = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "x.bundle",
            family="ernie_image",
            task="image_generation",
            precision="fp32",
        )
        values.update(kwargs)
        with pytest.raises(ValueError, match=match):
            build(BuildRequest(**values), None)
