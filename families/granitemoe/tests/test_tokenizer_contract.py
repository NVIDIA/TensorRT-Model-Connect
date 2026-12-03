# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.granitemoe.tokenizer_contract import validate_tokenizer

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors


def _tokenizer():
    model = models.BPE(
        vocab={"a": 0, "b": 1, "ab": 2},
        merges=[("a", "b")],
        continuing_subword_prefix="",
        end_of_word_suffix="",
    )
    reference = Tokenizer(model)
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.post_processor = processors.ByteLevel()
    return json.loads(reference.to_str())


@pytest.mark.parametrize(
    "change",
    [
        {"version": "1.1"},
        {"padding": {}},
        {"truncation": {}},
        {"normalizer": {"type": "Lowercase"}},
        {"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": True, "use_regex": True}},
        {"decoder": {"type": "WordPiece"}},
        {"post_processor": {"type": "TemplateProcessing"}},
        {"model": {"vocab": {}}},
    ],
)
def test_unsupported_tokenizer_layout_is_rejected_before_build(tmp_path, change):
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer_file.write_text(json.dumps(_tokenizer() | change), encoding="utf-8")
    changed_field = next(iter(change))
    expected_error = (
        "missing type"
        if changed_field == "model"
        else (
            "add_prefix_space"
            if changed_field == "pre_tokenizer"
            else (
                "requires type" if changed_field in {"decoder", "post_processor"} else changed_field
            )
        )
    )
    with pytest.raises(ValueError, match=expected_error):
        validate_tokenizer(tokenizer_file, vocab_size=4)


def test_bundle_retains_exact_validated_tokenizer_bytes(tmp_path):
    tokenizer = _tokenizer()
    tokenizer_file = tmp_path / "tokenizer.json"
    serialized = json.dumps(tokenizer, indent=2).encode("utf-8")
    tokenizer_file.write_bytes(serialized)
    assert validate_tokenizer(tokenizer_file, vocab_size=4) == serialized


def test_duplicate_vocab_ids_fail(tmp_path):
    tokenizer = _tokenizer()
    tokenizer["model"]["vocab"]["b"] = 0
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer_file.write_text(json.dumps(tokenizer), encoding="utf-8")
    with pytest.raises(ValueError, match="BPE vocabulary entry"):
        validate_tokenizer(tokenizer_file, vocab_size=4)
