# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the checkpoint's ALBERT Unigram tokenizer data for native inference."""

import json
import math


def _unicode_replacements(normalizer):
    replacements = {}
    for codepoint in range(0x110000):
        if 0xD800 <= codepoint <= 0xDFFF:
            continue
        char = chr(codepoint)
        normalized = normalizer.normalize_str(char)
        if normalized != char:
            replacements[char] = normalized
    return replacements


def _validate_vocab(vocab):
    seen = set()
    for entry in vocab:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not isinstance(entry[0], str)
            or not entry[0]
            or type(entry[1]) not in (float, int)
            or not math.isfinite(entry[1])
            or entry[0] in seen
        ):
            raise ValueError("nystromformer has an invalid or duplicate vocabulary entry")
        seen.add(entry[0])


def _validate_post_processor(processor, specials):
    if processor["type"] != "TemplateProcessing" or processor["single"] != [
        {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
        {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
    ]:
        raise ValueError("nystromformer tokenizer must frame one input with [CLS] and [SEP]")
    if processor["special_tokens"] != {
        token: {"id": token, "ids": [specials[token]], "tokens": [token]}
        for token in ("[CLS]", "[SEP]")
    }:
        raise ValueError("nystromformer tokenizer framing IDs must match the added tokens")


def export_tokenizer(directory, vocabulary_size):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    backend = tokenizer.backend_tokenizer
    data = json.loads(backend.to_str())
    model = data["model"]
    if (
        model["type"] != "Unigram"
        or len(model["vocab"]) != vocabulary_size
        or model.get("byte_fallback")
    ):
        raise ValueError(
            "nystromformer requires a matching Unigram vocabulary without byte fallback"
        )
    _validate_vocab(model["vocab"])
    replacements = [
        {"type": "Replace", "pattern": {"String": "``"}, "content": '"'},
        {"type": "Replace", "pattern": {"String": "''"}, "content": '"'},
    ]
    fold = [{"type": kind} for kind in ("NFKD", "StripAccents", "Lowercase")]
    spaces = {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}
    if data["normalizer"] != {
        "type": "Sequence",
        "normalizers": [*replacements, *fold, spaces, *fold, spaces],
    }:
        raise ValueError("nystromformer has an unsupported ALBERT normalizer")
    if data["pre_tokenizer"] != {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "WhitespaceSplit"},
            {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
        ],
    }:
        raise ValueError("nystromformer requires ALBERT whitespace splitting and Metaspace")
    additions = data["added_tokens"]
    specials = {}
    for item in additions:
        token = item["content"]
        token_id = item["id"]
        if (
            not item["special"]
            or item["single_word"]
            or item["normalized"]
            or item["rstrip"]
            or item["lstrip"] != (token == "[MASK]")
            or not 0 <= token_id < vocabulary_size
            or model["vocab"][token_id][0] != token
            or token in specials
        ):
            raise ValueError("nystromformer has unsupported added-token semantics")
        specials[token] = token_id
    if (
        set(specials) != {"[CLS]", "[SEP]", "[MASK]", "<unk>", "<pad>"}
        or model["unk_id"] != specials["<unk>"]
    ):
        raise ValueError("nystromformer tokenizer is missing expected special tokens")
    _validate_post_processor(data["post_processor"], specials)
    return {
        "vocab": model["vocab"],
        "specials": specials,
        "unicode_replacements": _unicode_replacements(backend.normalizer),
    }
