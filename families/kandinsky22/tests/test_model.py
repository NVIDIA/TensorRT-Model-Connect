# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from families.kandinsky22.model import build


@pytest.mark.parametrize(
    "change",
    [
        {"precision": "bf16"},
        {"quantization": "fp8"},
        {"precision": "fp16", "quantization": "nvfp4"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"max_sequence_length": 256},
        {"image_height": 256},
        {"image_width": 768},
    ],
)
def test_unsupported_profiles_are_rejected_before_loading_weights(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="kandinsky22",
        task="embedding_to_image",
        precision="fp32",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)
