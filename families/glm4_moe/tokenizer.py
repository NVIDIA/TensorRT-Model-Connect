# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the tokenizer subset implemented by the native GLM-4 MoE runtime."""

from tokenizers import Tokenizer

from .checkpoint_json import decode_object

# Split regex verbatim from zai-org/GLM-4.5-Air @ a24ceef6ce4f3536971efe9b778bdaa1bab18daa
# tokenizer.json (MIT License; see families/glm4_moe/NOTICE).
GLM4_MOE_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _check_byte_level_options(component: dict, label: str) -> None:
    if not isinstance(component, dict) or component.get("type") != "ByteLevel":
        raise ValueError(f"GLM-4 MoE tokenizer requires a ByteLevel {label}")
    for flag in ("add_prefix_space", "trim_offsets", "use_regex"):
        if flag in component and type(component[flag]) is not bool:
            raise ValueError(f"GLM-4 MoE tokenizer {label} {flag} must be a boolean")


# Independent implementation of the ByteLevel byte-to-Unicode symbol table.
def _byte_symbols() -> set[str]:
    extra = iter(range(256, 512))
    return {
        chr(byte if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174 else next(extra))
        for byte in range(256)
    }


def _validate_vocabulary(model: dict, added: list[dict]) -> None:
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not _byte_symbols().issubset(vocab):
        raise ValueError("GLM-4 MoE tokenizer vocabulary must contain all ByteLevel symbols")
    base_ids = list(vocab.values())
    if (
        "" in vocab
        or any(type(token) is not int for token in base_ids)
        or set(base_ids) != set(range(len(vocab)))
    ):
        raise ValueError("GLM-4 MoE base tokens must be nonempty with unique contiguous IDs")
    contents = [item.get("content") for item in added]
    added_ids = [item.get("id") for item in added]
    if (
        any(not isinstance(value, str) or not value or value in vocab for value in contents)
        or len(set(contents)) != len(contents)
        or any(type(token) is not int for token in added_ids)
        or set(added_ids) != set(range(len(vocab), len(vocab) + len(added)))
    ):
        raise ValueError("GLM-4 MoE added tokens must have unique text and contiguous IDs")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("GLM-4 MoE BPE merges must be a list")
    pairs = set()
    arrays = bool(merges) and isinstance(merges[0], list)
    for merge in merges:
        if not arrays:
            if not isinstance(merge, str):
                raise ValueError("GLM-4 MoE BPE merges must use one format")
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
            raise ValueError("GLM-4 MoE BPE merges must be unique known vocabulary pairs")
        pairs.add(tuple(merge))


def validate_tokenizer(serialized: str) -> Tokenizer:
    raw = decode_object(serialized)
    if raw.get("version") != "1.0" or any(
        raw.get(field) is not None for field in ("normalizer", "padding", "truncation")
    ):
        raise ValueError("GLM-4 MoE tokenizer requires unnormalized, unpadded tokenizer.json v1.0")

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
        raise ValueError("GLM-4 MoE tokenizer requires its native ByteLevel BPE model")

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
        raise ValueError("GLM-4 MoE tokenizer requires a Split and ByteLevel sequence")
    split, byte_level = parts
    pattern = split.get("pattern")
    if (
        split.get("type") != "Split"
        or split.get("behavior") != "Isolated"
        or split.get("invert") is not False
        or not isinstance(pattern, dict)
        or pattern.get("Regex") != GLM4_MOE_SPLIT_REGEX
        or byte_level.get("type") != "ByteLevel"
        or byte_level.get("add_prefix_space") is not False
        or byte_level.get("use_regex") is not False
    ):
        raise ValueError("GLM-4 MoE tokenizer requires an isolated regex Split and raw ByteLevel")
    _check_byte_level_options(byte_level, "pre-tokenizer")

    decoder = raw.get("decoder")
    _check_byte_level_options(decoder, "decoder")
    processor = raw.get("post_processor")
    if isinstance(processor, dict) and processor.get("type") == "Sequence":
        processors = processor.get("processors")
        if not isinstance(processors, list) or len(processors) != 1 or processors[0] is None:
            raise ValueError("GLM-4 MoE tokenizer requires an optional ByteLevel post-processor")
        processor = processors[0]
    if processor is not None:
        _check_byte_level_options(processor, "post-processor")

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
        raise ValueError("GLM-4 MoE tokenizer requires literal added tokens")
    _validate_vocabulary(model, added)
    tokenizer = Tokenizer.from_str(serialized)
    for item in added:
        if tokenizer.token_to_id(item["content"]) != item["id"]:
            raise ValueError(
                "GLM-4 MoE added token IDs must match Tokenizer.from_str assignment order"
            )
    return tokenizer
