# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from tokenizers import Tokenizer

from families.mm_grounding_dino.tokenizer import build_wordpiece_tokenizer, validate_phrase_tokens


def test_tokenizer_is_constructed_from_the_local_bert_vocab(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "cafe", "car", "."]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "BertTokenizer", "do_lower_case": True}), encoding="utf-8"
    )

    result = build_wordpiece_tokenizer(tmp_path).decode("utf-8")

    assert Tokenizer.from_str(result).encode("CAFÉ car.").ids == [2, 5, 6, 7, 3]
    assert json.loads(result)["model"]["vocab"]["car"] == 6
    assert not (tmp_path / "tokenizer.json").exists()
    with pytest.raises(ValueError, match="embedding table"):
        build_wordpiece_tokenizer(tmp_path, embedding_rows=7)



def test_added_id_must_have_a_matching_base_vocabulary_entry(tmp_path, monkeypatch):
    from transformers import BertTokenizer

    (tmp_path / "vocab.txt").write_text("[UNK]\n", encoding="utf-8")
    tokenizer = BertTokenizer(vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "[MASK]": 4})
    tokenizer.add_tokens(["extra"])
    monkeypatch.setattr(BertTokenizer, "from_pretrained", lambda *_, **__: tokenizer)

    with pytest.raises(ValueError, match="base vocabulary"):
        build_wordpiece_tokenizer(tmp_path, embedding_rows=32)



def test_phrase_delimiter_ids_match_native_masking():
    vocab = {"[CLS]": 101, "[SEP]": 102, ".": 1012, "?": 1029}
    validate_phrase_tokens(json.dumps({"model": {"vocab": vocab}}).encode())
    vocab["."] = 3
    with pytest.raises(ValueError, match="delimiter IDs"):
        validate_phrase_tokens(json.dumps({"model": {"vocab": vocab}}).encode())
