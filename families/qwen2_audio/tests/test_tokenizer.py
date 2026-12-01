# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from families.qwen2_audio.tokenizer import _validate_layout

FILENAME = Path(__file__).with_name("data") / "tokenizer-parity.json"


@pytest.mark.parametrize("field,value", [("decoder", None), ("truncation", {}), ("padding", {}),
                                         ("post_processor", {"type": "TemplateProcessing"})])
def test_builder_rejects_unsupported_tokenizer_layout(field, value):
    tokenizer = json.loads(FILENAME.read_bytes())["tokenizer"]
    tokenizer[field] = value
    with pytest.raises(ValueError, match="tokenizer"):
        _validate_layout(tokenizer, 512)


@pytest.mark.parametrize("merges", [[["ab", "a"], ["ab", "a"]], [["ab", "a"], "a b"],
                                    [["cat", "s"]], [["a", "a"]]])
def test_builder_rejects_non_native_merges(merges):
    tokenizer = json.loads(FILENAME.read_bytes())["tokenizer"]
    tokenizer["model"]["merges"] = merges
    with pytest.raises(ValueError, match="merge"):
        _validate_layout(tokenizer, 512)


@pytest.mark.parametrize("field,value", [("ignore_merges", True), ("unk_token", "<unk>"),
                                         ("byte_fallback", True), ("dropout", 0.1)])
def test_builder_rejects_unsupported_bpe_options(field, value):
    tokenizer = json.loads(FILENAME.read_bytes())["tokenizer"]
    tokenizer["model"][field] = value
    with pytest.raises(ValueError, match="BPE"):
        _validate_layout(tokenizer, 512)
