# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile the checkpoint's uncased Bert WordPiece data for native inference."""

import json
from operator import itemgetter
from pathlib import Path

from .config import Config, _unique


SPECIALS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
NORMALIZER = {
    "type": "BertNormalizer",
    "clean_text": True,
    "handle_chinese_chars": True,
    "strip_accents": None,
    "lowercase": True,
}


def _same_json(value, expected) -> bool:
    # Python equality equates booleans, integers and floats with the same value.
    return json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True)


def compile_tokenizer(path: Path, config: Config) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not _same_json(data.get("normalizer"), NORMALIZER) or data.get("pre_tokenizer") != {
        "type": "BertPreTokenizer"
    }:
        raise ValueError("SqueezeBERT requires the uncased Bert tokenizer")
    if data.get("padding") is not None or data.get("truncation") is not None:
        raise ValueError("SqueezeBERT requires an unpadded, untruncated tokenizer")
    model = data.get("model")
    if not isinstance(model, dict):
        raise ValueError("missing SqueezeBERT tokenizer model")
    if (
        model.get("type", "WordPiece") != "WordPiece"
        or model.get("unk_token") != "[UNK]"
        or model.get("continuing_subword_prefix") != "##"
        or type(model.get("max_input_chars_per_word")) is not int
        or model["max_input_chars_per_word"] != 100
    ):
        raise ValueError("SqueezeBERT requires the checkpoint's WordPiece configuration")
    vocabulary = _validated_vocabulary(model.get("vocab"), config)
    _validate_added(data.get("added_tokens"), vocabulary)
    _validate_frame(data.get("post_processor"), vocabulary)
    return {"vocab": vocabulary}


def _validated_vocabulary(vocabulary, config: Config) -> dict:
    if not isinstance(vocabulary, dict) or not all(
        token and "\0" not in token and type(idx) is int and 0 <= idx < config.vocab_size
        for token, idx in vocabulary.items()
    ):
        raise ValueError("invalid SqueezeBERT tokenizer vocabulary")
    if set(vocabulary.values()) != set(range(len(vocabulary))):
        raise ValueError("SqueezeBERT vocabulary IDs must be unique and contiguous")
    if not all(token in vocabulary for token in SPECIALS):
        raise ValueError("missing SqueezeBERT special token")
    if vocabulary["[PAD]"] != config.pad_token_id:
        raise ValueError("tokenizer padding token disagrees with model configuration")
    return vocabulary


def _validate_added(entries, vocabulary: dict) -> None:
    if not isinstance(entries, list) or len(entries) != len(SPECIALS):
        raise ValueError("expected the five SqueezeBERT special tokens")
    expected = [
        {
            "id": vocabulary[token],
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for token in SPECIALS
    ]
    if not all(isinstance(entry, dict) and type(entry.get("content")) is str for entry in entries):
        raise ValueError("invalid SqueezeBERT added-token entries")
    by_content = itemgetter("content")
    if not _same_json(sorted(entries, key=by_content), sorted(expected, key=by_content)):
        raise ValueError("unsupported SqueezeBERT added-token configuration")


def _validate_frame(processor, vocabulary: dict) -> None:
    single = [
        {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
        {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
    ]
    specials = {
        token: {"id": token, "ids": [vocabulary[token]], "tokens": [token]}
        for token in ("[CLS]", "[SEP]")
    }
    if (
        not isinstance(processor, dict)
        or processor.get("type") != "TemplateProcessing"
        or not _same_json(processor.get("single"), single)
        or not _same_json(processor.get("special_tokens"), specials)
    ):
        raise ValueError("SqueezeBERT requires the checkpoint's CLS, text, SEP template")
