# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export the pinned Kimi ranked byte vocabulary and its exact split pattern."""

import base64
import json


PATTERN = "|".join(
    [
        r"[\p{Han}]+",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)


def export_tokenizer(directory):
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapping = {byte: chr(byte) for byte in direct}
    for byte in range(256):
        if byte not in mapping:
            mapping[byte] = chr(256 + sum(b not in direct for b in range(byte)))
    vocab = {}
    for line in (directory / "tiktoken.model").read_text().splitlines():
        encoded, rank = line.split()
        piece = base64.b64decode(encoded, validate=True)
        token = "".join(mapping[b] for b in piece)
        if token in vocab:
            raise ValueError("Duplicate Kimi byte vocabulary entry")
        vocab[token] = int(rank)
    if set(vocab.values()) != set(range(len(vocab))):
        raise ValueError("Kimi byte vocabulary ranks must be contiguous")
    expected = json.loads((directory / "config.json").read_text())["vocab_size"]
    config = json.loads((directory / "tokenizer_config.json").read_text())
    declarations = config["added_tokens_decoder"]
    if any(
        not key.isascii() or not key.isdecimal() or str(int(key)) != key for key in declarations
    ):
        raise ValueError("Kimi added-token IDs must use canonical decimal keys")
    if type(expected) is not int or not 1 <= expected - len(vocab) <= 258:
        raise ValueError("Kimi tokenizer ID range exceeds the reference capacity of 258 added IDs")
    declared_ids = set(map(int, declarations))
    if not declared_ids or min(declared_ids) != len(vocab) or max(declared_ids) != expected - 1:
        raise ValueError("Kimi tokenizer ID range does not match the model vocabulary")
    if any(mapping[byte] not in vocab for byte in range(256)):
        raise ValueError("Kimi byte vocabulary must contain all 256 singleton bytes")
    special_names = {config[key] for key in ("bos_token", "eos_token", "pad_token", "unk_token")}
    special_names.update(config["additional_special_tokens"])
    added = []
    for index in range(len(vocab), expected):
        declaration = declarations.get(str(index), {})
        content = declaration.get("content", f"<|reserved_token_{index}|>")
        if not isinstance(content, str) or not content:
            raise ValueError("Kimi added-token content must be a nonempty string")
        added.append(
            dict(
                id=index,
                content=content,
                single_word=False,
                lstrip=False,
                rstrip=False,
                normalized=False,
                special=declaration.get("special", False) or content in special_names,
            )
        )
    if len({token["content"] for token in added}) != len(added):
        raise ValueError("Kimi added-token spellings must be unique")
    return dict(
        version="1.0",
        normalizer=None,
        post_processor=None,
        added_tokens=added,
        pre_tokenizer=dict(
            type="Sequence",
            pretokenizers=[
                dict(type="Split", pattern={"Regex": PATTERN}, behavior="Isolated", invert=False),
                dict(type="ByteLevel", add_prefix_space=False, use_regex=False, trim_offsets=False),
            ],
        ),
        decoder=dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False),
        model=dict(type="BPE", vocab=vocab, merges=[], rank_by_vocab=True),
    )
