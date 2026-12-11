# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from families.evolla.model import build


@pytest.mark.parametrize(
    "change",
    [
        {"precision": "fp16"},
        {"precision": "bf16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"image_height": 256},
        {"image_width": 256},
        {"max_sequence_length": 1024},
    ],
)
def test_unsupported_profiles_are_rejected_before_loading_weights(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="evolla",
        task="protein_text_to_text",
        precision="fp32",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)
