# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from families.easyanimate.model import build


@pytest.mark.parametrize(
    "change",
    [
        {"precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"image_width": 640},
        {"image_height": 32},
        {"max_sequence_length": 128},
        {"quantization": "int8"},
        {"quantization": "fp8"},
        {"quantization": "nvfp4", "fp32_layers": (0,)},
    ],
)
def test_unimplemented_profiles_are_rejected(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="easyanimate",
        task="text_to_video",
        precision="fp32",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)
