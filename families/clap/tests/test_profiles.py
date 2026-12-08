# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
from transformers import AutoTokenizer, ClapConfig

from families.clap.model import build


def request(tmp_path, length):
    return SimpleNamespace(
        model_dir=tmp_path,
        max_sequence_length=length,
        dynamic_kv_cache=False,
        task="text_to_embedding",
        backend="trt",
        precision="fp32",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization=None,
        fp32_layers=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
    )


@pytest.fixture
def config(monkeypatch):
    cfg = ClapConfig()
    monkeypatch.setattr(ClapConfig, "from_pretrained", lambda *_: cfg)
    return cfg.text_config


@pytest.mark.parametrize("length", [1, 2, 10000])
def test_invalid_word_profile_precedes_weights(tmp_path, config, length):
    with pytest.raises(ValueError, match="at least 3 tokens"):
        build(request(tmp_path, length), None)


@pytest.mark.parametrize(
    "pretokenizer",
    [
        None,
        {"type": "ByteLevel", "add_prefix_space": True, "use_regex": True},
        {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        {"type": "Sequence", "pretokenizers": []},
    ],
)
def test_unsupported_tokenizer_precedes_weights(tmp_path, config, monkeypatch, pretokenizer):
    tokenizer = SimpleNamespace(
        backend_tokenizer=SimpleNamespace(
            to_str=lambda: json.dumps({"pre_tokenizer": pretokenizer})
        )
    )
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: tokenizer)
    with pytest.raises(ValueError, match="ByteLevel pre-tokenizer"):
        build(request(tmp_path, 3), None)
