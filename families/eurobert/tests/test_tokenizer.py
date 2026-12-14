# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from tokenizers import Regex, Tokenizer, models, pre_tokenizers, processors

from families.eurobert.tokenizer import _SPLIT, _byte_symbols, load_tokenizer


@pytest.fixture
def tokenizer_data():
    vocab = {symbol: i for i, symbol in enumerate(sorted(_byte_symbols()))}
    tokenizer = Tokenizer(models.BPE(vocab, [], ignore_merges=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    eos = "<|end_of_text|>"
    tokenizer.add_special_tokens([eos])
    tokenizer.post_processor = processors.Sequence(
        [
            processors.ByteLevel(),
            processors.TemplateProcessing(single=f"$A {eos}", special_tokens=[(eos, 256)]),
        ]
    )
    return json.loads(tokenizer.to_str())


def test_valid_tokenizer(tmp_path, tokenizer_data):
    path = tmp_path / "tokenizer.json"
    payload = json.dumps(tokenizer_data).encode()
    path.write_bytes(payload)
    assert load_tokenizer(path, 257) == payload


@pytest.mark.parametrize("patch", ["duplicate", "gap", "pretokenizer", "eos", "capacity", "empty"])
def test_reject_incompatible_tokenizer(tmp_path, tokenizer_data, patch):
    path = tmp_path / "tokenizer.json"
    capacity = 257
    if patch == "duplicate":
        vocab = tokenizer_data["model"]["vocab"]
        vocab["a"] = vocab["b"]
    elif patch == "gap":
        tokenizer_data["model"]["vocab"]["a"] = 300
    elif patch == "empty":
        vocab = tokenizer_data["model"]["vocab"]
        vocab[""] = vocab.pop("a")
    elif patch == "pretokenizer":
        tokenizer_data["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = True
    elif patch == "eos":
        tokenizer_data["post_processor"]["processors"][1]["single"].pop()
    else:
        capacity = 256
    path.write_text(json.dumps(tokenizer_data), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid EuroBERT tokenizer"):
        load_tokenizer(path, capacity)


def test_missing_merge_operand_reports_invalid_input(tmp_path, tokenizer_data):
    model = tokenizer_data["model"]
    model["vocab"]["abc"] = 256
    model["merges"] = [["a", "bc"]]
    tokenizer_data["added_tokens"][0]["id"] = 257
    definition = tokenizer_data["post_processor"]["processors"][1]["special_tokens"]
    definition["<|end_of_text|>"]["ids"] = [257]
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(tokenizer_data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"invalid EuroBERT tokenizer:.*bc"):
        load_tokenizer(path, 258)


def test_unicode_generator_emits_family_owned_runs(tmp_path):
    from families.eurobert.tools.generate_unicode_classes import (
        LETTER,
        OTHER,
        SPACE,
        classes,
        render,
    )

    data = tmp_path / "UnicodeData.txt"
    props = tmp_path / "PropList.txt"
    data.write_text("4E00;<CJK Ideograph, First>;Lo\n4E02;<CJK Ideograph, Last>;Lo\n")
    props.write_text("0009..000D ; White_Space # controls\n")
    values = classes(data, props)
    assert values[0x4DFF:0x4E04] == [OTHER, LETTER, LETTER, LETTER, OTHER]
    assert values[8:15] == [OTHER, SPACE, SPACE, SPACE, SPACE, SPACE, OTHER]
    assert "namespace trtmc::eurobert::unicode_classes" in render(values)
