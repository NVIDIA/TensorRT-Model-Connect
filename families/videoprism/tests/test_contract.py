# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.videoprism.contract import attention_mask
from families.videoprism.model import build, parse_json


def request(**changes):
    fields = dict(
        task="text_video_to_relevance",
        backend="trt",
        precision="fp32",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        max_sequence_length=None,
        dynamic_kv_cache=False,
        quantization=None,
        fp32_layers=None,
        mtp_seq_len=None,
        graph_transform=None,
        model_dir=Path("."),
    )
    return SimpleNamespace(**(fields | changes))


@pytest.mark.parametrize(
    "dimensions",
    [
        {},
        {
            "image_height": 288,
            "image_width": 288,
            "video_num_frames": 16,
            "max_sequence_length": 64,
        },
    ],
)
def test_fixed_profile_reaches_checkpoint_loading(dimensions):
    with pytest.raises(FileNotFoundError, match="config.json"):
        build(request(**dimensions), None)


@pytest.mark.parametrize(
    "changes",
    [
        {"task": "image_to_class_scores"},
        {"precision": "fp16"},
        {"precision": "bf16"},
        {"max_batch_size": True},
        {"video_num_frames": 8},
        {"max_sequence_length": 65},
        {"quantization": "fp8"},
    ],
)
def test_unsupported_build_options_fail_before_io(changes):
    with pytest.raises(ValueError):
        build(request(**changes), None)


def test_text_attention_masks_padding_and_future_but_admits_cls():
    mask = attention_mask()
    assert mask.dtype == np.float32
    assert mask.shape == (1, 1, 65, 65)
    assert mask[0, 0, 0, 0] == 0
    assert (mask[0, 0, 0, 1:] == np.finfo(np.float32).min).all()
    assert (mask[0, 0, 64] == 0).all()


def test_checkpoint_json_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="Duplicate VideoPrism metadata key: hidden_size"):
        parse_json(b'{"vision_config":{"hidden_size":768,"hidden_size":768}}')
