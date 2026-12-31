# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from families.videoprism.contract import attention_mask
from families.videoprism.model import _validate_charsmap, _validate_vocabulary, build, parse_json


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
@pytest.mark.parametrize("precision", ["fp16", "FP16", "fp32"])
def test_fixed_profile_reaches_checkpoint_loading(dimensions, precision):
    with pytest.raises(FileNotFoundError, match="config.json"):
        build(request(precision=precision, **dimensions), None)


@pytest.mark.parametrize(
    "changes",
    [
        {"task": "image_to_class_scores"},
        {"precision": "bf16"},
        {"precision": "int8"},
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


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_checkpoint_json_rejects_nonfinite_numbers(value):
    with pytest.raises(ValueError, match="Non-finite VideoPrism JSON number"):
        parse_json('{"score": ' + value + "}")


@pytest.mark.parametrize(
    "vocab,diagnostic",
    [
        ([["same", 0], ["same", 1]], "Duplicate VideoPrism vocabulary piece"),
        ([["", 0]], "Invalid VideoPrism vocabulary piece or score"),
        ([["piece", "0.1"]], "Invalid VideoPrism vocabulary piece or score"),
        ([["piece", np.inf]], "Non-finite VideoPrism vocabulary score"),
    ],
)
def test_invalid_vocabulary_fails_before_engine_build(vocab, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        _validate_vocabulary(vocab)


def _charsmap(root=1 << 10, next_unit=0, pool=b"\0", trie_size=1024):
    trie = struct.pack("<256I", root, next_unit, *([0] * 254))
    return base64.b64encode(struct.pack("<I", trie_size) + trie + pool).decode("ascii")


def test_valid_precompiled_charsmap():
    _validate_charsmap(_charsmap())


@pytest.mark.parametrize(
    "encoded, diagnostic",
    [
        ("invalid!", "encoding"),
        ("AAAAAA==", "header"),
        (_charsmap(trie_size=1023), "trie size"),
        (_charsmap(pool=b"not terminated"), "string pool"),
        (_charsmap(pool=b"\xff\0"), "invalid start byte"),
        (_charsmap(root=0), "root"),
        (_charsmap(root=256 << 10), "trie offset"),
        (_charsmap(next_unit=(1 << 10) | 256), "leaf"),
        (_charsmap(next_unit=0x80000001), "replacement offset"),
    ],
)
def test_invalid_precompiled_charsmap(encoded, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        _validate_charsmap(encoded)
