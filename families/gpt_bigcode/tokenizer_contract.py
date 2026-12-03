# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the subset of tokenizer.json executed by the native tokenizer."""

from .config import parse_json_object


def _byte_alphabet() -> tuple[str, ...]:
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    return tuple(chr(value if value in direct else next(extra)) for value in range(256))


def load_tokenizer(data: bytes) -> dict:
    # Preserve the lexical distinction so unsigned ID checks match the native and reference parsers.
    return parse_json_object(
        data, "tokenizer.json", parse_int=lambda raw: -0.0 if raw == "-0" else int(raw)
    )


def _check_pipeline(document: dict, model: dict) -> None:
    pre = document.get("pre_tokenizer")
    parts = pre.get("pretokenizers") if isinstance(pre, dict) else None
    decoder = document.get("decoder")
    if (
        document.get("version") != "1.0"
        or any(
            document.get(key) is not None
            for key in ("normalizer", "post_processor", "padding", "truncation")
        )
        or model.get("type") != "BPE"
        or any(
            model.get(key) is not None
            for key in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix")
        )
        or any(
            model.get(key, False) is not False
            for key in ("fuse_unk", "byte_fallback", "ignore_merges")
        )
        or not isinstance(parts, list)
        or pre.get("type") != "Sequence"
        or len(parts) != 2
        or parts[0] != {"type": "Digits", "individual_digits": True}
        or not isinstance(parts[1], dict)
        or parts[1].get("type") != "ByteLevel"
        or parts[1].get("add_prefix_space") is not False
        or parts[1].get("use_regex") is not True
        or not isinstance(decoder, dict)
        or decoder.get("type") != "ByteLevel"
    ):
        raise ValueError(
            "GPTBigCode tokenizer requires literal specials and Digits + ByteLevel BPE"
        )


def _special_tokens(document: dict, vocab: dict) -> set[str]:
    added = document.get("added_tokens")
    if not isinstance(added, list) or len(added) > 256:
        raise ValueError("GPTBigCode tokenizer supports up to 256 literal special tokens")
    specials = set()
    for entry in added:
        if not isinstance(entry, dict):
            raise ValueError("GPTBigCode tokenizer added-token entries must be objects")
        content, token_id = entry.get("content"), entry.get("id")
        if (
            not isinstance(content, str)
            or not content
            or content in specials
            or type(token_id) is not int
            or vocab.get(content) != token_id
            or entry.get("special") is not True
            or any(
                entry.get(flag) is not False
                for flag in ("lstrip", "rstrip", "single_word", "normalized")
            )
        ):
            raise ValueError(
                "GPTBigCode tokenizer added tokens must be unique literal vocabulary specials"
            )
        specials.add(content)
    return specials


def _check_merges(merges: list, vocab: dict, specials: set[str]) -> None:
    seen = set()
    pair_encoding = bool(merges and isinstance(merges[0], list))
    for merge in merges:
        pair = merge if pair_encoding else merge.split(" ") if isinstance(merge, str) else None
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(part, str) and part for part in pair)
        ):
            raise ValueError("GPTBigCode tokenizer BPE merges must use one uniform pair encoding")
        left, right = pair
        if (left, right) in seen or any(
            token not in vocab or token in specials for token in (left, right, left + right)
        ):
            raise ValueError(
                "GPTBigCode tokenizer BPE merge is duplicate or outside the ordinary vocabulary"
            )
        seen.add((left, right))


def check_tokenizer(document: dict, vocab_size: int) -> None:
    model = document.get("model")
    if not isinstance(model, dict):
        raise ValueError("GPTBigCode tokenizer requires a BPE model")
    _check_pipeline(document, model)
    vocab, merges = model.get("vocab"), model.get("merges")
    if (
        not isinstance(vocab, dict)
        or len(vocab) != vocab_size
        or any(
            not key or type(value) is not int or not 0 <= value < vocab_size
            for key, value in vocab.items()
        )
        or len(set(vocab.values())) != vocab_size
        or not isinstance(merges, list)
    ):
        raise ValueError("GPTBigCode tokenizer requires contiguous vocabulary IDs and a merge list")
    specials = _special_tokens(document, vocab)
    byte_units = _byte_alphabet()
    if any(unit not in vocab or unit in specials for unit in byte_units[:192]):
        raise ValueError("GPTBigCode tokenizer requires ASCII and UTF-8 continuation byte units")
    alphabet = set(byte_units)
    if any(not alphabet.issuperset(token) for token in vocab.keys() - specials):
        raise ValueError("GPTBigCode tokenizer ordinary tokens must use the byte alphabet")
    _check_merges(merges, vocab, specials)
