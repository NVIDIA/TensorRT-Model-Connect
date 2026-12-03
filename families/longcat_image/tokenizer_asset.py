# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the Qwen2.5 tokenizer contract before building a LongCat bundle."""

import collections
import json

FAMILY = "longcat_image"


def check_tokenizer_ids(tokenizer_json: bytes, vocab_size: int) -> None:
    """Every token id must be a row of the decoder's embedding table."""
    raw = json.loads(tokenizer_json)
    vocabulary = raw["model"]["vocab"]
    ids = list(vocabulary.values())
    # ByteLevel maps UTF-8 bytes to the printable ones first, then to U+0100 onward.
    preserved = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    alphabet = {chr(ch) for ch in preserved} | {chr(256 + i) for i in range(256 - len(preserved))}
    if not alphabet <= vocabulary.keys():
        raise ValueError(f"{FAMILY} tokenizer is missing ByteLevel vocabulary entries")
    # One token per vocabulary id: the reference merges by operand ids, so a second token on
    # an id would merge like the first one, which the runtime's string matching cannot follow.
    counts = collections.Counter(i for i in ids if type(i) is int)
    shared = sorted(i for i, n in counts.items() if n > 1)
    if shared:
        raise ValueError(f"{FAMILY} tokenizer vocabulary ids {shared[:5]} are used by more than one token")
    ids += [item.get("id") for item in raw.get("added_tokens", [])]
    stray = [i for i in ids if type(i) is not int or not 0 <= i < vocab_size]
    if stray:
        raise ValueError(
            f"{FAMILY} tokenizer ids {stray[:5]} are outside the decoder vocabulary of {vocab_size}"
        )
    if set(vocabulary.values()) != set(range(len(vocabulary))):
        raise ValueError(f"{FAMILY} tokenizer base vocabulary IDs must be contiguous")
    # The reference gives a new added token the next id even where a sparse vocabulary gives
    # that row to another token, which then decodes as the added token.
    rows = {i: token for token, i in raw["model"]["vocab"].items()}
    for item in raw.get("added_tokens", []):
        holder = rows.get(item["id"], item.get("content"))
        if holder != item.get("content"):
            raise ValueError(
                f"{FAMILY} tokenizer.json added token {item.get('content')} has id {item['id']}, "
                f"the vocabulary row of {holder}"
            )


# The Split pattern of Qwen2.5's tokenizer.json, the one the runtime's tokenizer implements.
QWEN_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def check_merges(vocab: dict, merges, unsupported) -> None:
    """The merge table as the reference reads it, and one the runtime's batch merge reproduces.

    One entry format for the whole table (pairs, or "left right" strings with exactly one
    space, after any "#version" header lines); each operand and the result in the
    vocabulary; and no operand that only a merge of a later rank makes, so merging every
    occurrence of the best pair at once gives the reference's one-at-a-time result.
    """
    if not isinstance(merges, list):
        raise unsupported("merge", merges)
    strings = bool(merges) and isinstance(merges[0], str)
    pairs = []
    for entry in merges:
        if strings:
            if not isinstance(entry, str):
                raise unsupported("merge", entry)
            if entry.startswith("#version"):
                continue
            parts = entry.split(" ")
            if len(parts) != 2:
                raise unsupported("merge", entry)
        elif isinstance(entry, list) and len(entry) == 2 and all(isinstance(x, str) for x in entry):
            parts = entry
        else:
            raise unsupported("merge", entry)
        if parts[0] not in vocab or parts[1] not in vocab or parts[0] + parts[1] not in vocab:
            raise unsupported("merge", entry)
        pairs.append(tuple(parts))
    rank = {pair: index for index, pair in enumerate(pairs)}
    produced: dict[str, int] = {}
    for (left, right), index in rank.items():
        produced[left + right] = max(produced.get(left + right, -1), index)
    for (left, right), index in rank.items():
        if produced.get(left, -1) >= index or produced.get(right, -1) >= index:
            raise unsupported("merge", [left, right])


def check_tokenizer_layout(tokenizer_json: bytes) -> None:
    """The bundle's tokenizer must have Qwen2.5's layout, the one the runtime reproduces.

    The runtime rejects any other at load; the build rejects it first, with the same rules.
    """
    raw = json.loads(tokenizer_json)

    def unsupported(part, value):
        return ValueError(f"{FAMILY} tokenizer.json {part} is not supported: {json.dumps(value)}")

    def flag(item, key, fallback=False):
        """A boolean option: absent or null is `fallback`, anything but a boolean is refused."""
        value = item.get(key)
        if value is None:
            return fallback
        if not isinstance(value, bool):
            raise unsupported(key, value)
        return value

    def bytelevel_layout(value):
        return (
            isinstance(value, dict)
            and value.get("type") == "ByteLevel"
            and isinstance(value.get("add_prefix_space"), bool)
            and isinstance(value.get("trim_offsets"), bool)
            and ("use_regex" not in value or isinstance(value["use_regex"], bool))
        )

    if not isinstance(raw, dict):
        raise unsupported("document", raw)

    def is_nfc(norm):
        if not isinstance(norm, dict):
            return False
        if norm.get("type") == "NFC":
            return True
        children = norm.get("normalizers")
        return norm.get("type") == "Sequence" and isinstance(children, list) and all(map(is_nfc, children))

    if raw.get("version", "1.0") != "1.0":
        raise unsupported("version", raw["version"])
    normalizer = raw.get("normalizer")
    if normalizer is not None and not is_nfc(normalizer):
        raise unsupported("normalizer", normalizer)
    for field in ("truncation", "padding"):
        if raw.get(field) is not None:
            raise unsupported(field, raw[field])
    post = raw.get("post_processor")
    if post is not None and not bytelevel_layout(post):
        raise unsupported("post_processor", post)
    pre = raw.get("pre_tokenizer")
    steps = pre.get("pretokenizers") if isinstance(pre, dict) and pre.get("type") == "Sequence" else None
    split, byte_level = steps if isinstance(steps, list) and len(steps) == 2 else ({}, {})
    pattern = split.get("pattern") if isinstance(split, dict) else None
    if not (
        isinstance(split, dict)
        and isinstance(byte_level, dict)
        and split.get("type") == "Split"
        and isinstance(pattern, dict)
        and pattern.get("Regex") == QWEN_SPLIT_PATTERN
        and split.get("behavior") == "Isolated"
        and split.get("invert") is False
        and bytelevel_layout(byte_level)
        and not flag(byte_level, "add_prefix_space", True)
        and not flag(byte_level, "use_regex", True)
    ):
        raise unsupported("pre_tokenizer", pre)
    decoder = raw.get("decoder")
    if not bytelevel_layout(decoder):
        raise unsupported("decoder", decoder)
    bpe = raw.get("model")
    if not isinstance(bpe, dict) or not isinstance(bpe.get("vocab"), dict):
        raise unsupported("model", bpe if not isinstance(bpe, dict) else "without a vocab object")
    model_section = {k: v for k, v in bpe.items() if k not in ("vocab", "merges")}
    if (
        model_section.get("type", "BPE") != "BPE"
        or flag(model_section, "byte_fallback")
        or flag(model_section, "ignore_merges")
        or model_section.get("dropout") is not None
        or model_section.get("unk_token") is not None
        or model_section.get("continuing_subword_prefix") not in (None, "")
        or model_section.get("end_of_word_suffix") not in (None, "")
    ):
        raise unsupported("model", model_section)
    check_merges(bpe["vocab"], bpe.get("merges"), unsupported)
    added = raw.get("added_tokens", [])
    if not isinstance(added, list):
        raise unsupported("added_tokens", added)
    for token in added:
        if (
            not isinstance(token, dict)
            or not isinstance(token.get("content"), str)
            or type(token.get("id")) is not int
        ):
            raise ValueError(
                f"{FAMILY} tokenizer.json added token needs a string content and an integer id: "
                f"{json.dumps(token)}"
            )
        if not token["content"]:
            raise ValueError(f"{FAMILY} tokenizer.json added token needs a nonempty content: {json.dumps(token)}")
        if "special" in token and not isinstance(token["special"], bool):
            raise unsupported("special", token["special"])
        if any(flag(token, option) for option in ("lstrip", "rstrip", "single_word", "normalized")):
            raise unsupported("added token option", token)
