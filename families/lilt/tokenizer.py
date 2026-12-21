# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the checkpoint tokenizer against the native ByteLevel BPE contract."""

import json

from .checkpoint import unique_json_object


def _matches(actual, expected):
    return all(
        type(actual.get(key)) is type(value) and actual[key] == value
        for key, value in expected.items()
    )


def _byte_alphabet():
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    remapped = iter(range(256, 512))
    return {chr(value if value in direct else next(remapped)) for value in range(256)}


def _validate_vocabulary(vocab, vocab_size):
    if (
        not isinstance(vocab, dict)
        or len(vocab) != vocab_size
        or any(not token or type(index) is not int for token, index in vocab.items())
        or set(vocab.values()) != set(range(vocab_size))
        or not _byte_alphabet() <= vocab.keys()
    ):
        raise ValueError("LiLT tokenizer vocabulary does not match the checkpoint")


def _validate_special_tokens(added, vocab, vocab_size):
    ids = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": vocab_size - 1}
    if not isinstance(added, list) or len(added) != len(ids):
        raise ValueError("Unexpected LiLT added tokens")
    for token in added:
        content = token.get("content")
        if not isinstance(content, str) or content not in ids:
            raise ValueError("Unexpected LiLT special token")
        index = ids.pop(content)
        if vocab.get(content) != index or not _matches(
            token,
            dict(
                id=index, special=True, single_word=False, rstrip=False, lstrip=content == "<mask>"
            ),
        ):
            raise ValueError("Invalid LiLT special token")


def _validate_merges(rules, vocab):
    if not isinstance(rules, list) or len(rules) > len(vocab):
        raise ValueError("Invalid LiLT tokenizer merge rules")
    seen = set()
    strings = bool(rules) and isinstance(rules[0], str)
    for rule in rules:
        if strings and isinstance(rule, str):
            pair = rule.split(" ")
        elif not strings and isinstance(rule, list):
            pair = rule
        else:
            raise ValueError("Inconsistent LiLT tokenizer merge rules")
        if len(pair) != 2 or not all(
            isinstance(part, str) and part and " " not in part and part in vocab for part in pair
        ):
            raise ValueError("Invalid LiLT tokenizer merge")
        left, right = pair
        if left + right not in vocab or (left, right) in seen:
            raise ValueError("Missing or duplicate LiLT BPE merge")
        seen.add((left, right))


def load_tokenizer(path, vocab_size):
    if not 0 < path.stat().st_size <= 8 * 1024 * 1024:
        raise ValueError("Invalid LiLT tokenizer size")
    with path.open("rb") as file:
        data = file.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Invalid LiLT tokenizer size")
    tokenizer = json.loads(data, object_pairs_hook=unique_json_object)
    pre = tokenizer["pre_tokenizer"]
    post = tokenizer["post_processor"]
    model = tokenizer["model"]
    if (
        not _matches(tokenizer, dict(version="1.0", normalizer=None, truncation=None, padding=None))
        or not {"normalizer", "truncation", "padding"} <= tokenizer.keys()
        or not _matches(pre, dict(type="ByteLevel", add_prefix_space=True, use_regex=True))
        or not _matches(
            post,
            dict(type="RobertaProcessing", add_prefix_space=True, cls=["<s>", 0], sep=["</s>", 2]),
        )
        or not _matches(
            model,
            dict(
                type="BPE",
                dropout=None,
                unk_token=None,
                continuing_subword_prefix="",
                end_of_word_suffix="",
                fuse_unk=False,
            ),
        )
        or not {"dropout", "unk_token"} <= model.keys()
        or model.get("byte_fallback", False) is not False
        or model.get("ignore_merges", False) is not False
    ):
        raise ValueError("Unsupported LiLT ByteLevel BPE tokenizer configuration")
    vocab = model["vocab"]
    _validate_vocabulary(vocab, vocab_size)
    _validate_special_tokens(tokenizer["added_tokens"], vocab, vocab_size)
    _validate_merges(model["merges"], vocab)
    return data
