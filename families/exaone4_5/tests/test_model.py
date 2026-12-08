# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject tokenizer transformations that the native adapter cannot honor."""

import pytest
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)

from families.exaone4_5.config import ModelConfig
from families.exaone4_5.model import _FRAME_TOKENS, _validate_tokenizer

from .test_config import checkpoint_config


@pytest.mark.parametrize("defect", ["post_processor", "vocabulary"])
def test_tokenizer_rejects_unsupported_encoding(tmp_path, defect):
    vocab = {f"unused{i}": i for i in range(80)}
    for content, idx in {"[BOS]": 1, **_FRAME_TOKENS}.items():
        del vocab[f"unused{idx}"]
        vocab[content] = idx
    if defect == "vocabulary":
        vocab["unused79"] = 100
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex("."), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(
        [AddedToken(content, normalized=False, special=True) for content in _FRAME_TOKENS]
    )
    if defect == "post_processor":
        tokenizer.post_processor = processors.TemplateProcessing(
            single="[BOS] $A", special_tokens=[("[BOS]", 1)]
        )
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    raw_config = checkpoint_config()
    raw_config["vocab_size"] = raw_config["text_config"]["vocab_size"] = 80
    with pytest.raises(ValueError, match=defect):
        _validate_tokenizer(tmp_path, ModelConfig.from_dict(raw_config))
