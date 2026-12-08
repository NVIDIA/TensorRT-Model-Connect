# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from families.afmoe.model import _tokenizer_assets


def test_builder_rejects_a_loadable_bpe_with_an_unsupported_layout(tmp_path):
    vocab = {"<|begin_of_text|>": 0, "<|im_end|>": 1}
    vocab.update(
        {
            symbol: index
            for index, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()), 2)
        }
    )
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<|begin_of_text|> $A",
        special_tokens=[("<|begin_of_text|>", 0)],
    )
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "generation_config.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|im_end|>",
            }
        )
    )
    with pytest.raises(ValueError, match="pre-tokenizer"):
        _tokenizer_assets(tmp_path, 260)


@pytest.mark.parametrize("sequence", [("A", "A"), ("B",), ()])
def test_builder_requires_one_sequence_a(tmp_path, sequence):
    from families.afmoe.model import _TOKENIZER_PATTERNS

    vocab = {
        symbol: index for index, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()), 2)
    }
    vocab.update({"<|begin_of_text|>": 0, "<|im_end|>": 1})
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.add_special_tokens(["<|begin_of_text|>", "<|im_end|>"])
    tokenizer.decoder = decoders.ByteLevel()
    raw = json.loads(tokenizer.to_str())
    raw["normalizer"] = {"type": "Sequence", "normalizers": []}
    raw["pre_tokenizer"] = {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Digits", "individual_digits": False},
            *[
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": False,
                }
                for pattern in _TOKENIZER_PATTERNS
            ],
            {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": True,
                "use_regex": False,
            },
        ],
    }
    raw["post_processor"] = {
        "type": "Sequence",
        "processors": [
            {
                "type": "ByteLevel",
                "add_prefix_space": True,
                "trim_offsets": False,
                "use_regex": True,
            },
            {
                "type": "TemplateProcessing",
                "single": [
                    {"Sequence": {"id": identifier, "type_id": 0}} for identifier in sequence
                ],
                "pair": [],
                "special_tokens": {},
            },
        ],
    }
    source = json.dumps(raw, ensure_ascii=False)
    Tokenizer.from_str(source)
    (tmp_path / "tokenizer.json").write_text(source, encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|im_end|>",
            }
        )
    )
    (tmp_path / "generation_config.json").write_text("{}")
    with pytest.raises(ValueError, match="Sequence A"):
        _tokenizer_assets(tmp_path, len(vocab))


def test_checkpoint_notices_preserve_source_bytes(tmp_path):
    from families.afmoe.model import _checkpoint_notices

    (tmp_path / "LICENSE").write_bytes(b"License text\n")
    (tmp_path / "NOTICE").write_bytes(b"Attribution text\n")
    assert _checkpoint_notices(tmp_path) == {
        "checkpoint-LICENSE.txt": b"License text\n",
        "checkpoint-NOTICE": b"Attribution text\n",
    }


def test_checkpoint_requires_license_file(tmp_path):
    from families.afmoe.model import _checkpoint_notices

    with pytest.raises(FileNotFoundError, match="LICENSE"):
        _checkpoint_notices(tmp_path)


@pytest.mark.parametrize("option", ["padding", "truncation"])
def test_rejects_serialized_sequence_processing(option):
    from families.afmoe.model import _validate_tokenizer_layout

    with pytest.raises(ValueError, match=rf"serialized {option}"):
        _validate_tokenizer_layout({option: {}}, {}, [])
