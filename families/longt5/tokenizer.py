# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalize the published tokenizer JSON's legacy Metaspace spelling."""

import json
from pathlib import Path

from tokenizers import Tokenizer

from .config import _unique_fields


def tokenizer_bytes(path: Path) -> bytes:
    source = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    tokenizer = Tokenizer.from_str(json.dumps(source))
    normalized = tokenizer.to_str()
    data = json.loads(normalized)
    space = {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True}
    if (
        data["normalizer"]["type"] != "Precompiled"
        or data["pre_tokenizer"] != {
            "type": "Sequence", "pretokenizers": [{"type": "WhitespaceSplit"}, space]
        }
        or data["decoder"] != space
        or data["model"]["type"] != "Unigram"
        or data["model"]["unk_id"] != 2
        or data["model"]["byte_fallback"]

        or tokenizer.encode("").ids != [1]
        or data["truncation"] is not None
        or data["padding"] is not None
    ):
        raise ValueError("LongT5 requires the checkpoint Unigram tokenizer layout")
    validate_tokenizer_data(data)
    return normalized.encode("utf-8")


def validate_tokenizer_data(data: dict) -> None:
    """Check the serialized Unigram layout understood by the native loader."""
    model = data["model"]
    vocab = model["vocab"]
    if len(vocab) != 32100:
        raise ValueError("LongT5 tokenizer requires 32100 vocabulary pieces")
    if any(not piece or len(piece.encode("utf-8")) > 256 or not -1000 <= score <= 0
           for piece, score in vocab):
        raise ValueError("LongT5 tokenizer has an invalid vocabulary piece")
    if len({piece for piece, _ in vocab}) != len(vocab):
        raise ValueError("LongT5 tokenizer has duplicate vocabulary pieces")
    expected = {0: "<pad>", 1: "</s>", 2: "<unk>"}
    expected.update({32100 - 1 - index: f"<extra_id_{index}>" for index in range(100)})
    flags = dict(single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
    added = data["added_tokens"]
    if len(added) != len(expected):
        raise ValueError("LongT5 tokenizer has an invalid special-token table")
    seen = set()
    for token in added:
        index = token["id"]
        content = token["content"]
        if (
            type(index) is not int
            or index in seen
            or expected.get(index) != content
            or vocab[index][0] != content
            or any(token[key] is not value for key, value in flags.items())
        ):
            raise ValueError("LongT5 tokenizer has unsupported special-token rules")
        seen.add(index)
    post = data["post_processor"]
    sequence = {"Sequence": {"id": "A", "type_id": 0}}
    eos = {"SpecialToken": {"id": "</s>", "type_id": 0}}
    if (
        post["type"] != "TemplateProcessing"
        or post["single"] != [sequence, eos]
        or post["special_tokens"]["</s>"]["ids"] != [1]
    ):
        raise ValueError("LongT5 tokenizer requires a single trailing EOS")
