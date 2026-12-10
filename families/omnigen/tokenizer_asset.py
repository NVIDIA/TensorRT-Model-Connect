# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the tokenizer features used by the OmniGen runtime."""

import json

from .model import _unique_object

_NORMALIZER = {
    "type": "Sequence",
    "normalizers": [
        {"type": "Prepend", "prepend": "▁"},
        {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
    ],
}


def checked_tokenizer(path):
    data = path.read_bytes()
    doc = json.loads(data, object_pairs_hook=_unique_object)
    model = doc["model"]
    single = doc["post_processor"]["single"]
    special = doc["post_processor"]["special_tokens"]
    if (
        doc["normalizer"] != _NORMALIZER
        or doc["pre_tokenizer"] is not None
        or doc.get("truncation") is not None
        or doc.get("padding") is not None
        or model["type"] != "BPE"
        or model["unk_token"] != "<unk>"
        or model["byte_fallback"] is not True
        or model.get("ignore_merges", False)
        or any(model.get(key) is not None for key in ("dropout", "continuing_subword_prefix", "end_of_word_suffix"))
        or single != [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]
        or special["<s>"]["ids"] != [1]
    ):
        raise ValueError("OmniGen requires the Llama fast tokenizer layout")
    vocab = model["vocab"]
    if (
        not isinstance(vocab, dict)
        or len(vocab) != 32000
        or any(not token or type(value) is not int for token, value in vocab.items())
        or set(vocab.values()) != set(range(32000))
        or any(f"<0x{byte:02X}>" not in vocab for byte in range(256))
    ):
        raise ValueError("OmniGen has an incompatible base tokenizer vocabulary")
    merges = model["merges"]
    if not isinstance(merges, list) or any(
        not isinstance(pair, list)
        or len(pair) != 2
        or any(not isinstance(part, str) or part not in vocab for part in pair)
        or "".join(pair) not in vocab
        for pair in merges
    ):
        raise ValueError("OmniGen tokenizer merges must be vocabulary string pairs")
    if len({tuple(pair) for pair in merges}) != len(merges):
        raise ValueError("OmniGen tokenizer merges must be unique")
    added = doc["added_tokens"]
    if any(
        any(token.get(key) is not False for key in ("lstrip", "single_word", "normalized"))
        or type(token.get("rstrip")) is not bool
        or type(token.get("id")) is not int
        or not 0 <= token["id"] < 32064
        or not isinstance(token.get("content"), str)
        or not token["content"]
        or (token["id"] < 32000 and vocab.get(token["content"]) != token["id"])
        or (token["id"] >= 32000 and token["content"] in vocab)
        for token in added
    ) or any(len({token[key] for token in added}) != len(added) for key in ("id", "content")):
        raise ValueError("OmniGen has incompatible added tokens")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_buffer(data)
    for token, expected in {
        "<unk>": 0, "<s>": 1, "</s>": 2, "<|user|>": 32010, "<|end|>": 32007,
        "<|assistant|>": 32001, "<img>": 32045, "</img>": 32046, "<|diffusion|>": 32048,
    }.items():
        if tokenizer.token_to_id(token) != expected:
            raise ValueError(f"OmniGen has an incompatible tokenizer ID for {token}")
    return data
