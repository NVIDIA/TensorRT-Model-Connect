# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from families.cogview3_plus.model import build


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
    ],
)
def test_unimplemented_profiles_are_rejected(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="cogview3_plus",
        task="text_to_image",
        precision="fp32",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


def test_bf16_and_fp32_builds_pass_validation(tmp_path):
    for precision in ("bf16", "BF16", "fp32"):
        request = BuildRequest(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="cogview3_plus",
            task="text_to_image",
            precision=precision,
        )
        # Validation passes; the build then stops at the missing pipeline index.
        with pytest.raises(FileNotFoundError):
            build(request, None)
