# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize the published BERT and multilingual T5 tokenizer variants."""

import json
import math
from pathlib import Path

from .checkpoint import verify_config

BERT_SPECIAL = {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "[MASK]": 103}
T5_SPECIAL = {"<pad>": 0, "</s>": 1, "<unk>": 2}


def _validate_tokens(data, special, start=None, end=None):
    name = data["model"]["type"]
    added = data["added_tokens"]
    if not isinstance(added, list) or len(added) != len(special):
        raise ValueError(f"{name}: unexpected added token count")
    seen = set()
    for item in added:
        content = item["content"]
        if content not in special or content in seen:
            raise ValueError(f"{name}: unexpected added token {content!r}")
        seen.add(content)
        verify_config(
            name,
            item,
            {
                "id": special[content],
                "special": True,
                "normalized": False,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
            },
        )
    single = [{"Sequence": {"id": "A", "type_id": 0}}]
    if start:
        single.insert(0, {"SpecialToken": {"id": start, "type_id": 0}})
    if end:
        single.append({"SpecialToken": {"id": end, "type_id": 0}})
    post = data["post_processor"]
    verify_config(name, post, {"type": "TemplateProcessing", "single": single})
    for token in (start, end):
        if token:
            entry = post["special_tokens"][token]
            verify_config(name, entry, {"id": token, "tokens": [token], "ids": [special[token]]})
            if type(entry["ids"][0]) is not int:
                raise ValueError(f"{name}: template token id must be an integer")


def validate_assets(bert, t5):
    verify_config(
        "BERT tokenizer",
        bert,
        {
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": True,
                "handle_chinese_chars": True,
                "strip_accents": None,
                "lowercase": True,
            },
            "pre_tokenizer": {"type": "BertPreTokenizer"},
        },
    )
    verify_config(
        "BERT WordPiece",
        bert["model"],
        {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
        },
    )
    vocab = bert["model"]["vocab"]
    verify_config("BERT vocabulary", vocab, BERT_SPECIAL)
    if (
        len(vocab) != 47020
        or any(type(id_) is not int for id_ in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("HunyuanDiT BERT requires contiguous vocabulary ids in [0, 47020)")
    _validate_tokens(bert, BERT_SPECIAL, "[CLS]", "[SEP]")

    verify_config(
        "T5 tokenizer",
        t5,
        {
            "normalizer": None,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "WhitespaceSplit"},
                    {
                        "type": "Metaspace",
                        "replacement": "▁",
                        "prepend_scheme": "always",
                        "split": True,
                    },
                ],
            },
        },
    )
    verify_config(
        "T5 unigram", t5["model"], {"type": "Unigram", "unk_id": 2, "byte_fallback": False}
    )
    vocab = t5["model"]["vocab"]
    if not isinstance(vocab, list) or not 3 <= len(vocab) <= 250112:
        raise ValueError(
            "HunyuanDiT T5 vocabulary exceeds the encoder embedding table or omits special tokens"
        )
    pieces = set()
    for entry in vocab:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not isinstance(entry[0], str)
            or not entry[0]
            or entry[0] in pieces
            or type(entry[1]) not in (float, int)
            or not math.isfinite(entry[1])
        ):
            raise ValueError("HunyuanDiT T5 vocabulary contains an invalid or duplicate piece")
        pieces.add(entry[0])
    if any(vocab[id_][0] != token for token, id_ in T5_SPECIAL.items()):
        raise ValueError("HunyuanDiT T5 tokenizer requires the published special-token prefix")
    _validate_tokens(t5, T5_SPECIAL, end="</s>")


def tokenizer_assets(root: Path) -> tuple[bytes, bytes]:
    from transformers import AutoTokenizer

    def load(directory: str) -> bytes:
        tokenizer = AutoTokenizer.from_pretrained(
            root / directory, local_files_only=True, trust_remote_code=False
        )
        return tokenizer.backend_tokenizer.to_str().encode("utf-8")

    bert, t5 = load("tokenizer"), load("tokenizer_2")
    validate_assets(json.loads(bert), json.loads(t5))
    return bert, t5
