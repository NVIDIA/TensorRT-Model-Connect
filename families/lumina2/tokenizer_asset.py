# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize the pinned Gemma tokenizer's BPE rules."""

import json

from .checkpoint import _same, _unique_object


def validate_tokenizer(data):
    if len(data) > 24 * 1024 * 1024 or b"\x00" in data:
        raise ValueError("invalid Gemma tokenizer section size or contents")
    config = json.loads(data, object_pairs_hook=_unique_object)
    if not isinstance(config, dict) or config.get("version") != "1.0":
        raise ValueError("Gemma tokenizer must be a version 1.0 object")
    model = config.get("model", {})
    expected = {
        "type": "BPE", "dropout": None, "unk_token": "<unk>",
        "continuing_subword_prefix": None, "end_of_word_suffix": None,
        "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
    }
    if not isinstance(model, dict) or any(not _same(model.get(key, object()), value) for key, value in expected.items()):
        raise ValueError("unsupported Gemma BPE model")
    if config.get("normalizer") != {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}:
        raise ValueError("unsupported Gemma BPE normalizer")
    if not _same(config.get("pre_tokenizer"), {
        "type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False,
    }):
        raise ValueError("unsupported Gemma BPE pre-tokenizer")
    processor = config.get("post_processor")
    if not isinstance(processor, dict):
        raise ValueError("unsupported Gemma BPE post-processing")
    special = processor.get("special_tokens")
    if (
        processor.get("type") != "TemplateProcessing"
        or not _same(processor.get("single"), [
            {"SpecialToken": {"id": "<bos>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
        ])
        or not isinstance(special, dict)
        or not _same(special.get("<bos>"), {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]})
        or config.get("padding") is not None or config.get("truncation") is not None
    ):
        raise ValueError("unsupported Gemma BPE post-processing")
    vocab = model.get("vocab")
    if (
        not isinstance(vocab, dict) or len(vocab) != 256000 or "" in vocab
        or any(type(value) is not int for value in vocab.values())
        or set(vocab.values()) != set(range(256000))
        or any(vocab.get(token) != index for index, token in enumerate(("<pad>", "<eos>", "<bos>", "<unk>")))
    ):
        raise ValueError("invalid Gemma vocabulary")
    if any(("\t" if byte == 9 else f"<0x{byte:02X}>") not in vocab for byte in range(256)):
        raise ValueError("Gemma BPE is missing byte fallback tokens")
    merges = model.get("merges")
    if not isinstance(merges, list) or not 1 <= len(merges) <= 1000000:
        raise ValueError("Gemma BPE needs a merge list")
    seen = set()
    for rule in merges:
        if not isinstance(rule, str):
            raise ValueError("Gemma BPE merge rules must be strings")
        parts = rule.split(" ")
        if len(parts) != 2 or not all(parts):
            raise ValueError("invalid Gemma BPE merge rule")
        left, right = parts
        if left not in vocab or right not in vocab or left + right not in vocab:
            raise ValueError("invalid Gemma BPE merge rule")
        if rule in seen:
            raise ValueError("duplicate Gemma BPE merge rule")
        seen.add(rule)
    added_tokens = config.get("added_tokens")
    if not isinstance(added_tokens, list) or len(added_tokens) > 256:
        raise ValueError("invalid Gemma added token list")
    seen.clear()
    for token in added_tokens:
        if not isinstance(token, dict):
            raise ValueError("invalid Gemma added token")
        content = token.get("content")
        token_id = token.get("id")
        if (
            not isinstance(content, str) or not content or content in seen
            or type(token_id) is not int or vocab.get(content) != token_id
            or any(token.get(flag) is not False for flag in ("single_word", "lstrip", "rstrip", "normalized"))
        ):
            raise ValueError("invalid Gemma added token")
        seen.add(content)
