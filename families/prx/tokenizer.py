# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the offline Gemma BPE tokenizer used by PRX."""

import json

from tokenizers import Tokenizer

from .config import VOCAB_SIZE, _unique_json_object


def tokenizer_asset(path):
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique_json_object)
    model = data["model"]
    if (
        model["type"] != "BPE"
        or model["byte_fallback"] is not True
        or model["dropout"] is not None
        or model.get("ignore_merges", False)
        or model["continuing_subword_prefix"] is not None
        or model["end_of_word_suffix"] is not None
        or data["pre_tokenizer"] is not None
        or data["decoder"]
        != {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ],
        }
        or data["normalizer"] != {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        or data["post_processor"]["type"] != "TemplateProcessing"
        or data["post_processor"]["single"] != [{"Sequence": {"id": "A", "type_id": 0}}]
        or data["padding"] is not None
        or data["truncation"] is not None
    ):
        raise ValueError("Unsupported PRX tokenizer profile")
    _validate_vocabulary(model, data["added_tokens"])
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    if tokenizer.get_vocab_size() != VOCAB_SIZE or tokenizer.token_to_id("<pad>") != 0:
        raise ValueError("PRX tokenizer vocabulary must match the encoder")
    return raw


def _validate_vocabulary(model, added_tokens):
    vocab = model["vocab"]
    if (
        not isinstance(vocab, dict)
        or len(vocab) != VOCAB_SIZE
        or any(not piece or type(token_id) is not int for piece, token_id in vocab.items())
        or set(vocab.values()) != set(range(VOCAB_SIZE))
    ):
        raise ValueError("PRX tokenizer vocabulary IDs must be unique and dense")
    if any(
        f"<0x{byte:02X}>" not in vocab and (byte >= 128 or chr(byte) not in vocab)
        for byte in range(256)
    ):
        raise ValueError("PRX tokenizer requires a complete byte fallback")
    for token in added_tokens:
        key = token["content"]
        if (
            not key
            or key not in vocab
            or type(token["id"]) is not int
            or vocab[key] != token["id"]
            or any(
                token[name] is not False
                for name in ("single_word", "lstrip", "rstrip", "normalized")
            )
        ):
            raise ValueError("PRX tokenizer added token does not match the vocabulary")
    seen = set()
    for merge in model["merges"]:
        if not isinstance(merge, list) or len(merge) != 2:
            raise ValueError("PRX tokenizer merges must be token pairs")
        left, right = merge
        if (
            left not in vocab
            or right not in vocab
            or left + right not in vocab
            or (left, right) in seen
        ):
            raise ValueError("PRX tokenizer merge is invalid or duplicated")
        seen.add((left, right))
