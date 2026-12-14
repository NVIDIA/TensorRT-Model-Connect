# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the checkpoint's offline Gemma tokenizer for native BPE execution."""

import json


def export_tokenizer(directory, config):
    # The generic Transformers tokenizer can fall back to whitespace splitting
    # when the checkpoint contains only tokenizer.model. Select Gemma explicitly.
    from transformers import GemmaTokenizer

    tokenizer = GemmaTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    if (
        tokenizer.bos_token_id != config.bos
        or tokenizer.eos_token_id != config.eos
        or tokenizer.encode("", add_special_tokens=True) != [config.bos]
    ):
        raise ValueError("VaultGemma requires a single BOS and no automatic EOS")
    raw = json.loads(tokenizer.backend_tokenizer.to_str())
    expected_decoder = [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
    ]
    if (
        raw["normalizer"] != {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        or raw["decoder"] != {"type": "Sequence", "decoders": expected_decoder}
        or any(raw[name] is not None for name in ("pre_tokenizer", "truncation", "padding"))
    ):
        raise ValueError("Unsupported VaultGemma tokenizer normalization")
    model = raw["model"]
    if (
        model["type"] != "BPE"
        or model["unk_token"] != tokenizer.unk_token
        or model["byte_fallback"] is not True
        or model["ignore_merges"] is not False
        or any(
            model[name] is not None
            for name in ("dropout", "continuing_subword_prefix", "end_of_word_suffix")
        )
    ):
        raise ValueError("Unsupported VaultGemma BPE configuration")
    return _native_tables(model, raw["added_tokens"], config.vocab, config.bos)


def _native_tables(model, added_tokens, vocab, bos):
    vocabulary = model["vocab"]
    if (
        "" in vocabulary
        or any(type(token_id) is not int for token_id in vocabulary.values())
        or len(vocabulary) != vocab
        or set(vocabulary.values()) != set(range(vocab))
    ):
        raise ValueError("VaultGemma BPE vocabulary must match the embedding rows")
    pieces = [""] * vocab
    for token, token_id in vocabulary.items():
        pieces[token_id] = token
    try:
        byte_ids = {vocabulary[f"<0x{value:02X}>"] for value in range(256)}
    except KeyError as error:
        raise ValueError("VaultGemma BPE vocabulary lacks complete byte fallback") from error

    added = {}
    for item in added_tokens:
        token_id = item["id"]
        if (
            any(item[name] for name in ("lstrip", "rstrip", "single_word", "normalized"))
            or type(token_id) is not int
            or type(item["special"]) is not bool
            or vocabulary.get(item["content"]) != token_id
            or token_id in byte_ids
            or token_id in added
        ):
            raise ValueError("Unsupported VaultGemma added token")
        added[token_id] = item["special"]
    if added.get(bos) is not True:
        raise ValueError("VaultGemma BOS must be a special token")

    merges = []
    seen = set()
    for pair in model["merges"]:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Invalid VaultGemma BPE merge")
        left, right = pair
        try:
            inputs = (vocabulary[left], vocabulary[right])
            result = vocabulary[left + right]
        except KeyError as error:
            raise ValueError("VaultGemma BPE merge refers to a missing piece") from error
        if inputs in seen:
            raise ValueError("Duplicate VaultGemma BPE merge")
        seen.add(inputs)
        merges.append([*inputs, result])
    return {"pieces": pieces, "merges": merges, "added": list(added.items())}
