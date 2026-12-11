# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from families.mistral4.model import build


@pytest.mark.parametrize(
    "change",
    [
        {"precision": "fp16"},
        {"precision": "bf16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"image_height": 224},
        {"image_width": 224},
        {"video_num_frames": 5},
        {"max_sequence_length": 128},
        {"quantization": "fp8"},
    ],
)
def test_unsupported_profiles_are_rejected_before_weight_loading(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="mistral4",
        task="conditional_text_generation",
        precision="fp32",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)
