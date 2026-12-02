# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from tokenizers import Tokenizer

from families.mm_grounding_dino.tokenizer import build_wordpiece_tokenizer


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
