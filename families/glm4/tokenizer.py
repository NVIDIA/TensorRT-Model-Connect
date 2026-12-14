# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the tokenizer subset implemented by the native GLM4 runtime."""

from tokenizers import Tokenizer

from .checkpoint_json import decode_object


def _byte_symbols() -> set[str]:
    extra = iter(range(256, 512))
    return {
        chr(byte if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174 else next(extra))
        for byte in range(256)
    }


def _validate_vocabulary(model: dict, added: list[dict]) -> None:
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not _byte_symbols().issubset(vocab):
        raise ValueError("GLM4 tokenizer vocabulary must contain all ByteLevel symbols")
    base_ids = list(vocab.values())
    if (
        "" in vocab
        or any(type(token) is not int for token in base_ids)
        or set(base_ids) != set(range(len(vocab)))
    ):
        raise ValueError("GLM4 base tokens must be nonempty with unique contiguous IDs")
    contents = [item.get("content") for item in added]
    added_ids = [item.get("id") for item in added]
    if (
        any(not isinstance(value, str) or not value or value in vocab for value in contents)
        or len(set(contents)) != len(contents)
        or any(type(token) is not int for token in added_ids)
        or set(added_ids) != set(range(len(vocab), len(vocab) + len(added)))
    ):
        raise ValueError("GLM4 added tokens must have unique text and contiguous IDs")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("GLM4 BPE merges must be a list")
    pairs = set()
    arrays = bool(merges) and isinstance(merges[0], list)
    for merge in merges:
        if not arrays:
            if not isinstance(merge, str):
                raise ValueError("GLM4 BPE merges must use one format")
            if merge.startswith("#version"):
                continue
            merge = merge.split(" ")
        if (
            not isinstance(merge, list)
            or len(merge) != 2
            or any(not isinstance(token, str) or token not in vocab for token in merge)
            or "".join(merge) not in vocab
            or tuple(merge) in pairs
        ):
            raise ValueError("GLM4 BPE merges must be unique known vocabulary pairs")
        pairs.add(tuple(merge))


def validate_tokenizer(serialized: str) -> Tokenizer:
    raw = decode_object(serialized)
    if raw.get("version") != "1.0" or any(
        raw.get(field) is not None for field in ("normalizer", "padding", "truncation")
    ):
        raise ValueError("GLM4 tokenizer requires unnormalized, unpadded tokenizer.json v1.0")

    model = raw.get("model", {})
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or model.get("byte_fallback") is not False
        or model.get("fuse_unk") is not False
        or type(model.get("ignore_merges", False)) is not bool
        or any(
            model.get(field) is not None
            for field in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix")
        )
    ):
        raise ValueError("GLM4 tokenizer requires its native ByteLevel BPE model")

    pre = raw.get("pre_tokenizer", {})
    parts = (
        pre.get("pretokenizers")
        if isinstance(pre, dict) and pre.get("type") == "Sequence"
        else None
    )
    if (
        not isinstance(parts, list)
        or len(parts) != 2
        or not all(isinstance(part, dict) for part in parts)
    ):
        raise ValueError("GLM4 tokenizer requires a Split and ByteLevel sequence")
    split, byte_level = parts
    pattern = split.get("pattern")
    if (
        split.get("type") != "Split"
        or split.get("behavior") != "Isolated"
        or split.get("invert") is not False
        or not isinstance(pattern, dict)
        or not isinstance(pattern.get("Regex"), str)
        or byte_level.get("type") != "ByteLevel"
        or byte_level.get("add_prefix_space") is not False
        or byte_level.get("use_regex") is not False
    ):
        raise ValueError("GLM4 tokenizer requires an isolated regex Split and raw ByteLevel")

    decoder = raw.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise ValueError("GLM4 tokenizer requires a ByteLevel decoder")
    processor = raw.get("post_processor")
    if isinstance(processor, dict) and processor.get("type") == "Sequence":
        processors = processor.get("processors")
        if not isinstance(processors, list) or len(processors) != 1 or processors[0] is None:
            raise ValueError("GLM4 tokenizer requires an optional ByteLevel post-processor")
        processor = processors[0]
    if processor is not None and (
        not isinstance(processor, dict) or processor.get("type") != "ByteLevel"
    ):
        raise ValueError("GLM4 tokenizer requires an optional ByteLevel post-processor")

    added = raw.get("added_tokens")
    if not isinstance(added, list) or any(
        not isinstance(item, dict)
        or item.get("special") is not True
        or any(
            item.get(field) is not False
            for field in ("single_word", "lstrip", "rstrip", "normalized")
        )
        for item in added
    ):
        raise ValueError("GLM4 tokenizer requires literal special added tokens")
    _validate_vocabulary(model, added)
    return Tokenizer.from_str(serialized)
