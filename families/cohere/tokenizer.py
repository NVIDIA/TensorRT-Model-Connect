# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the tokenizer subset implemented by the native Cohere runtime.

The runtime matches literal added tokens, NFC-normalizes the remaining text,
isolates every numeric character, splits with the GPT-2 ByteLevel expression
and applies byte-level BPE. Text prefixes receive the BOS template.
"""

from tokenizers import Tokenizer

from .checkpoint_json import decode_object

BOS_TOKEN = "<BOS_TOKEN>"


def _byte_symbols() -> set[str]:
    extra = iter(range(256, 512))
    return {
        chr(byte if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174 else next(extra))
        for byte in range(256)
    }


def _validate_vocabulary(model: dict, added: list[dict]) -> None:
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not _byte_symbols().issubset(vocab):
        raise ValueError("Cohere tokenizer vocabulary must contain all ByteLevel symbols")
    base_ids = list(vocab.values())
    if (
        "" in vocab
        or any(type(token) is not int for token in base_ids)
        or len(set(base_ids)) != len(base_ids)
        or any(not 0 <= token < len(vocab) + len(added) for token in base_ids)
    ):
        raise ValueError("Cohere base tokens must be nonempty with unique in-range IDs")
    contents = [item.get("content") for item in added]
    added_ids = [item.get("id") for item in added]
    if (
        any(not isinstance(value, str) or not value for value in contents)
        or len(set(contents)) != len(contents)
        or any(type(token) is not int for token in added_ids)
        or len(set(added_ids)) != len(added_ids)
        or any(vocab.get(text, token) != token for text, token in zip(contents, added_ids))
    ):
        raise ValueError("Cohere added tokens must have unique text and IDs")
    # Added tokens either repeat a base entry or fill the gaps of the base IDs.
    if set(base_ids) | set(added_ids) != set(range(len(set(base_ids) | set(added_ids)))):
        raise ValueError("Cohere token IDs must be contiguous")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("Cohere BPE merges must be a list")
    pairs = set()
    arrays = bool(merges) and isinstance(merges[0], list)
    for merge in merges:
        if not arrays:
            if not isinstance(merge, str):
                raise ValueError("Cohere BPE merges must use one format")
            merge = merge.split(" ")
        if (
            not isinstance(merge, list)
            or len(merge) != 2
            or any(not isinstance(token, str) or token not in vocab for token in merge)
            or "".join(merge) not in vocab
            or tuple(merge) in pairs
        ):
            raise ValueError("Cohere BPE merges must be unique known vocabulary pairs")
        pairs.add(tuple(merge))


def _validate_post_processor(processor: object, added: list[dict]) -> None:
    bos = next((item["id"] for item in added if item.get("content") == BOS_TOKEN), None)
    single = [
        {"SpecialToken": {"id": BOS_TOKEN, "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
    ]
    if (
        bos is None
        or not isinstance(processor, dict)
        or processor.get("type") != "TemplateProcessing"
        or processor.get("single") != single
        or processor.get("special_tokens")
        != {BOS_TOKEN: {"id": BOS_TOKEN, "ids": [bos], "tokens": [BOS_TOKEN]}}
    ):
        raise ValueError("Cohere tokenizer must prepend only <BOS_TOKEN> to a single sequence")


def validate_tokenizer(serialized: str) -> Tokenizer:
    raw = decode_object(serialized)
    if (
        raw.get("version") != "1.0"
        or raw.get("normalizer") != {"type": "NFC"}
        or any(raw.get(field) is not None for field in ("padding", "truncation"))
    ):
        raise ValueError("Cohere tokenizer requires NFC-normalized, unpadded tokenizer.json v1.0")

    model = raw.get("model", {})
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or model.get("byte_fallback") is not False
        or model.get("fuse_unk") is not False
        or model.get("ignore_merges", False) is not False
        or any(
            model.get(field) is not None
            for field in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix")
        )
    ):
        raise ValueError("Cohere tokenizer requires its native ByteLevel BPE model")

    expected_pre = {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Digits", "individual_digits": True},
            {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": True,
                "use_regex": True,
            },
        ],
    }
    if raw.get("pre_tokenizer") != expected_pre:
        raise ValueError("Cohere tokenizer requires individual Digits then regex ByteLevel")
    decoder = raw.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise ValueError("Cohere tokenizer requires a ByteLevel decoder")

    added = raw.get("added_tokens")
    if not isinstance(added, list) or any(
        not isinstance(item, dict)
        or type(item.get("special")) is not bool
        or any(
            item.get(field) is not False
            for field in ("single_word", "lstrip", "rstrip", "normalized")
        )
        for item in added
    ):
        raise ValueError("Cohere tokenizer requires literal, unnormalized added tokens")
    _validate_vocabulary(model, added)
    _validate_post_processor(raw.get("post_processor"), added)
    return Tokenizer.from_str(serialized)
