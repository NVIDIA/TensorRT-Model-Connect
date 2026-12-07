# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the checkpoint tokenizer contract before committing a bundle."""

import json


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate AuraFlow tokenizer key {key!r}")
        result[key] = value
    return result


def _same_json(actual, expected) -> bool:
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def validate_tokenizer(payload: bytes, rows: int) -> None:
    document = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_unique_object)
    # Reject JSON values the native UTF-8 parser cannot read, including unpaired
    # Unicode surrogates and the Python decoder's non-standard float constants.
    json.dumps(document, allow_nan=False, ensure_ascii=False).encode("utf-8")
    model = document["model"]
    post = document["post_processor"]
    if (
        document["normalizer"] is not None
        or not _same_json(document["pre_tokenizer"], {
            "type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": False,
        })
        or post["type"] != "TemplateProcessing"
        or not _same_json(post["single"], [
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "</s>", "type_id": 0}},
        ])
        or not _same_json(post["special_tokens"]["</s>"]["ids"], [2])
        or model["type"] != "BPE"
        or model["byte_fallback"] is not True
        or any(model[key] is not None for key in ("dropout", "continuing_subword_prefix", "end_of_word_suffix"))
        or model.get("ignore_merges", False) is not False
    ):
        raise ValueError("unsupported AuraFlow tokenizer layout")

    vocab = model["vocab"]
    occupied = set()
    for token, token_id in vocab.items():
        if not token or type(token_id) is not int or not 0 <= token_id < rows or token_id in occupied:
            raise ValueError("invalid AuraFlow tokenizer vocabulary entry")
        occupied.add(token_id)
    if vocab.get("<s>") != 1 or vocab.get("</s>") != 2:
        raise ValueError("AuraFlow tokenizer has invalid padding or EOS IDs")
    if any(f"<0x{byte:02X}>" not in vocab for byte in range(256)):
        raise ValueError("AuraFlow tokenizer is missing byte fallback entries")

    special = set()
    if not isinstance(document["added_tokens"], list):
        raise ValueError("invalid AuraFlow tokenizer added tokens")
    for token in document["added_tokens"]:
        name, token_id = token["content"], token["id"]
        if (
            not isinstance(name, str) or not name or name in special
            or type(token_id) is not int or not 0 <= token_id < rows
            or (vocab[name] != token_id if name in vocab else token_id in occupied)
            or token["special"] is not True
            or any(token[key] is not False for key in ("lstrip", "rstrip", "single_word", "normalized"))
        ):
            raise ValueError("invalid AuraFlow tokenizer added token")
        special.add(name)
        occupied.add(token_id)

    seen = set()
    if not isinstance(model["merges"], list):
        raise ValueError("invalid AuraFlow tokenizer merges")
    string_form = not model["merges"] or isinstance(model["merges"][0], str)
    for merge in model["merges"]:
        if isinstance(merge, str) != string_form:
            raise ValueError("mixed AuraFlow tokenizer merge formats")
        parts = merge.split(" ", 1) if isinstance(merge, str) else merge
        if not isinstance(parts, list) or len(parts) != 2 or any(not isinstance(part, str) for part in parts):
            raise ValueError("invalid AuraFlow tokenizer merge")
        left, right = parts
        pair = (left, right)
        if pair in seen or left not in vocab or right not in vocab or left + right not in vocab:
            raise ValueError("invalid AuraFlow tokenizer merge")
        seen.add(pair)
