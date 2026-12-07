# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from families.zamba2 import model


def _request(tmp_path: Path, **overrides):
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
        "image_height": None,
        "image_width": None,
        "video_num_frames": None,
        "verbose": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize(
    ("overrides", "exc"),
    [
        ({"task": "text_generation"}, ValueError),
        ({"backend": "rtx"}, ValueError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"precision": "fp16"}, ValueError),
        ({"precision": "fp32"}, ValueError),
        ({"max_batch_size": 2}, ValueError),
        ({"tensor_parallel_size": 2}, ValueError),
        ({"context_parallel_size": 2}, ValueError),
        ({"quantization": "fp8"}, ValueError),
        ({"fp32_layers": (0,)}, ValueError),
        ({"graph_transform": "custom"}, ValueError),
        ({"mtp_seq_len": 2}, ValueError),
        ({"image_height": 224}, ValueError),
        ({"image_width": 224}, ValueError),
        ({"video_num_frames": 8}, ValueError),
    ],
)
def test_build_rejects_unsupported_request_options(tmp_path: Path, overrides, exc) -> None:
    with pytest.raises(exc):
        model.build(_request(tmp_path, **overrides), writer=None)
