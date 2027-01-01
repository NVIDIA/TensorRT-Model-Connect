# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.tvp.model import PRECISIONS, build
from families.tvp.support import TASK


def _request(**overrides):
    fields = {
        "task": TASK,
        "precision": "fp16",
        "backend": "trt",
        "dynamic_kv_cache": False,
        "max_batch_size": 1,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "quantization": None,
        "fp32_layers": None,
        "graph_transform": None,
        "max_sequence_length": None,
        "image_height": None,
        "image_width": None,
        "video_num_frames": None,
        "mtp_seq_len": None,
        "model_dir": "/nonexistent",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_precisions():
    assert PRECISIONS == ("fp16", "fp32")


@pytest.mark.parametrize("precision", ["bf16", "fp8", "int8"])
def test_refuse_unsupported_precision_before_loading(precision):
    with pytest.raises(ValueError, match="fp16 or FP32"):
        build(_request(precision=precision), writer=None)


def test_refuse_quantization_before_loading():
    with pytest.raises(ValueError, match="48 frames"):
        build(_request(quantization="fp8"), writer=None)
