# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.higgs_audio_v2.model import build


def test_dynamic_cache_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "audio.bundle",
        "higgs_audio_v2",
        "audio_generation",
        "fp32",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(request, None)


def test_text_profile_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "audio.bundle",
        "higgs_audio_v2",
        "audio_generation",
        "fp32",
        max_sequence_length=300,
    )
    with pytest.raises(ValueError, match="512-token"):
        build(request, None)


@pytest.mark.parametrize(
    ("precision", "quantization", "error", "match"),
    [
        ("bf16", None, ValueError, "fp16 or fp32"),
        ("fp32", "fp8", ValueError, "requires fp16"),
        ("fp16", "nvfp4", ValueError, "none or fp8"),
    ],
)
def test_unsupported_precision_and_quantization_are_rejected(
    tmp_path, precision, quantization, error, match
):
    request = BuildRequest(
        tmp_path,
        tmp_path / "audio.bundle",
        "higgs_audio_v2",
        "audio_generation",
        precision,
        quantization=quantization,
    )
    with pytest.raises(error, match=match):
        build(request, None)
