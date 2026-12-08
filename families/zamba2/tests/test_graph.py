# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from families.zamba2 import model
from tensorrt_model_connect import BuildRequest


def _request(tmp_path: Path, **overrides) -> BuildRequest:
    defaults = {
        "model_dir": tmp_path,
        "output_path": tmp_path / "out.bundle",
        "family": "zamba2",
        "task": "text_continuation",
        "precision": "bf16",
        "backend": "trt",
        "max_batch_size": 1,
        "max_sequence_length": 64,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "dynamic_kv_cache": False,
        "quantization": None,
        "fp32_layers": (),
        "graph_transform": None,
        "mtp_seq_len": None,
        "max_prefill_tokens": None,
        "image_height": None,
        "image_width": None,
        "video_num_frames": None,
        "verbose": False,
    }
    defaults.update(overrides)
    return BuildRequest(**defaults)


@pytest.mark.parametrize(
    ("overrides", "exc", "match"),
    [
        ({"task": "text_generation"}, ValueError, "TensorRT backend and text_continuation"),
        ({"backend": "trt_rtx"}, ValueError, "TensorRT backend and text_continuation"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "dynamic_kv_cache"),
        ({"precision": "fp16"}, ValueError, "single BF16 sequence"),
        ({"precision": "fp32"}, ValueError, "single BF16 sequence"),
        ({"max_batch_size": 2}, ValueError, "single BF16 sequence"),
        ({"tensor_parallel_size": 2}, ValueError, "single BF16 sequence"),
        ({"context_parallel_size": 2}, ValueError, "single BF16 sequence"),
        ({"quantization": "fp8"}, ValueError, "single BF16 sequence"),
        ({"fp32_layers": (0,)}, ValueError, "single BF16 sequence"),
        ({"graph_transform": lambda net: net}, ValueError, "single BF16 sequence"),
        ({"mtp_seq_len": 2}, ValueError, "single BF16 sequence"),
        ({"image_height": 224}, ValueError, "single BF16 sequence"),
        ({"image_width": 224}, ValueError, "single BF16 sequence"),
        ({"video_num_frames": 8}, ValueError, "single BF16 sequence"),
    ],
)
def test_build_rejects_unsupported_request_options(
    tmp_path: Path, overrides, exc, match: str
) -> None:
    with pytest.raises(exc, match=match):
        model.build(_request(tmp_path, **overrides), writer=None)
