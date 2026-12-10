# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Video-LLaVA tokenizer.json against the native runtime contract."""

from __future__ import annotations

from .config import ModelConfig, parse_json

MAX_VOCABULARY = 262144
MAX_MERGES = 131072
MAX_ADDED = 64
SPACE = "\u2581"

EXPECTED_PRE_TOKENIZER = {
    "type": "Metaspace",
    "replacement": SPACE,
    "prepend_scheme": "first",
    "split": False,
}

EXPECTED_DECODER = {
    "type": "Sequence",
    "decoders": [
        {"type": "Replace", "pattern": {"String": SPACE}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
        {"type": "Strip", "content": " ", "start": 1, "stop": 0},
    ],
}


def _check_id(value, upper: int, label: str) -> int:
    if type(value) is not int or not 0 <= value < upper:
        raise ValueError(f"Invalid Video-LLaVA tokenizer {label}")
    return value


def _strict_equal(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _strict_equal(actual[k], expected[k]) for k in expected
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_equal(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def _encode_piece_len(
    text: str,
    *,
    at_start: bool,
    ids: dict[str, int],
    special_ids: list[bool],
    merges: dict[tuple[int, int], tuple[int, int]],
) -> int:
    """Count BPE tokens for a non-special text segment matching runtime/tokenizer.cpp."""
    symbols: list[int] = []
    if at_start and text and not text.startswith(" ") and not text.startswith(SPACE):
        symbols.append(ids[SPACE])
    for ch in text:
        piece = SPACE if ch == " " else ch
        tid = ids.get(piece, -1)
        if tid >= 0 and not special_ids[tid]:
            symbols.append(tid)
        else:
            for byte in piece.encode("utf-8"):
                symbols.append(ids[f"<0x{byte:02X}>"])
    while len(symbols) >= 2:
        best: tuple[int, int, int] | None = None
        for idx in range(len(symbols) - 1):
            rule = merges.get((symbols[idx], symbols[idx + 1]))
            if rule is not None:
                cand = (rule[0], idx, rule[1])
                if best is None or cand < best:
                    best = cand
        if best is None:
            break
        _, idx, merged = best
        symbols[idx : idx + 2] = [merged]
    return len(symbols)


def inspect_tokenizer(content: bytes, config: ModelConfig) -> tuple[int, int]:
    """Validate tokenizer.json and return (vocab_size, mandatory_framing_tokens)."""
    if b"\x00" in content:
        raise ValueError("Video-LLaVA tokenizer.json must not contain NUL bytes")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Video-LLaVA tokenizer.json must be valid UTF-8") from exc
    doc = parse_json(text, "tokenizer.json")
    if doc.get("version") != "1.0":
        raise ValueError("Video-LLaVA tokenizer version must be '1.0'")
    if doc.get("truncation") is not None:
        raise ValueError("Video-LLaVA tokenizer does not support truncation")
    if "normalizer" not in doc or doc["normalizer"] is not None:
        raise ValueError("Video-LLaVA tokenizer requires an explicit null normalizer")
    if not _strict_equal(doc.get("pre_tokenizer"), EXPECTED_PRE_TOKENIZER):
        raise ValueError("Video-LLaVA tokenizer requires Metaspace(prepend_scheme='first', split=False)")
    if not _strict_equal(doc.get("decoder"), EXPECTED_DECODER):
        raise ValueError("Video-LLaVA tokenizer decoder does not match SentencePiece ByteFallback")

    model = doc.get("model")
    if not isinstance(model, dict):
        raise ValueError("Video-LLaVA tokenizer model must be an object")
    if (
        model.get("type") != "BPE"
        or model.get("byte_fallback") is not True
        or model.get("unk_token") != "<unk>"
        or model.get("dropout") is not None
        or model.get("continuing_subword_prefix") is not None
        or model.get("end_of_word_suffix") is not None
        or model.get("ignore_merges", False) is not False
    ):
        raise ValueError("Unsupported Video-LLaVA BPE tokenizer model fields")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not 1 <= len(vocab) <= min(MAX_VOCABULARY, config.text.vocab_size):
        raise ValueError("Invalid Video-LLaVA base vocabulary")
    base_size = len(vocab)
    tokens: list[str | None] = [None] * base_size
    ids: dict[str, int] = {}
    for token, raw_id in vocab.items():
        if not isinstance(token, str) or not 1 <= len(token.encode("utf-8")) <= 256:
            raise ValueError("Invalid Video-LLaVA base token")
        tid = _check_id(raw_id, base_size, f"base id for {token!r}")
        if tokens[tid] is not None:
            raise ValueError(f"Duplicate Video-LLaVA base token ID {tid}")
        tokens[tid] = token
        ids[token] = tid

    if SPACE not in ids:
        raise ValueError("Video-LLaVA tokenizer misses base metaspace token")

    added = doc.get("added_tokens")
    if not isinstance(added, list) or not 1 <= len(added) <= MAX_ADDED:
        raise ValueError("Invalid Video-LLaVA added_tokens table")
    special_ids = [False] * base_size
    for entry in added:
        if not isinstance(entry, dict):
            raise ValueError("Invalid Video-LLaVA added_tokens entry")
        tid = _check_id(entry.get("id"), min(MAX_VOCABULARY, config.text.vocab_size), "added token id")
        token = entry.get("content")
        if (
            not isinstance(token, str)
            or not 2 <= len(token.encode("utf-8")) <= 256
            or not token.startswith("<")
            or not token.endswith(">")
            or entry.get("special") is not True
            or entry.get("normalized") is not False
            or entry.get("single_word") is not False
            or entry.get("lstrip") is not False
            or entry.get("rstrip") is not False
        ):
            raise ValueError(f"Unsupported Video-LLaVA added token {token!r}")
        if token not in ("<image>", "<video>") and ("<image>" in token or "<video>" in token):
            raise ValueError(f"Added token {token!r} must not shadow <image> or <video> media markers")
        if token in ids and ids[token] != tid:
            raise ValueError(f"Conflicting Video-LLaVA added token ID for {token!r}")
        if tid == len(tokens):
            tokens.append(token)
            special_ids.append(False)
            ids[token] = tid
        if tid >= len(tokens) or tokens[tid] != token or special_ids[tid]:
            raise ValueError(f"Non-contiguous or duplicate Video-LLaVA added token ID {tid}")
        special_ids[tid] = True

    if special_ids[ids[SPACE]]:
        raise ValueError("Video-LLaVA metaspace token must not be special")

    padding = doc.get("padding")
    if padding is not None:
        if (
            not isinstance(padding, dict)
            or padding.get("strategy") != "BatchLongest"
            or padding.get("direction") not in ("Left", "Right")
            or padding.get("pad_to_multiple_of") is not None
            or padding.get("pad_token") != "<pad>"
            or "<pad>" not in ids
            or not special_ids[ids["<pad>"]]
            or _check_id(padding.get("pad_id"), len(tokens), "pad_id") != ids["<pad>"]
            or _check_id(padding.get("pad_type_id"), 1, "pad_type_id") != 0
        ):
            raise ValueError("Unsupported Video-LLaVA tokenizer padding")

    required_specials = {
        "<unk>": None,
        "<s>": config.bos_token_id,
        "</s>": config.eos_token_id,
        "<image>": config.image_token_id,
        "<video>": config.video_token_id,
    }
    for token, expected_id in required_specials.items():
        if token not in ids or not special_ids[ids[token]]:
            raise ValueError(f"Missing required special token {token!r}")
        if expected_id is not None and ids[token] != expected_id:
            raise ValueError(f"Special token {token!r} ID {ids[token]} does not match config {expected_id}")

    for byte in range(256):
        token = f"<0x{byte:02X}>"
        if token not in vocab or special_ids[ids[token]]:
            raise ValueError(f"Missing Video-LLaVA byte fallback token {token}")

    merges = model.get("merges")
    if not isinstance(merges, list) or len(merges) > MAX_MERGES:
        raise ValueError("Invalid Video-LLaVA merge table")
    merge_rules: dict[tuple[int, int], tuple[int, int]] = {}
    for index, entry in enumerate(merges):
        if not isinstance(entry, str):
            raise ValueError("Video-LLaVA merges must be uniform string pairs")
        if index == 0 and entry.startswith("#version"):
            continue
        parts = entry.split(" ")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Malformed Video-LLaVA BPE merge {entry!r}")
        left = ids.get(parts[0], -1)
        right = ids.get(parts[1], -1)
        result = ids.get(parts[0] + parts[1], -1)
        if (
            left < 0
            or right < 0
            or result < 0
            or special_ids[left]
            or special_ids[right]
            or special_ids[result]
        ):
            raise ValueError(f"Invalid Video-LLaVA BPE merge {entry!r}")
        pair = (left, right)
        if pair in merge_rules:
            raise ValueError(f"Duplicate Video-LLaVA BPE merge {entry!r}")
        merge_rules[pair] = (len(merge_rules), result)

    post = doc.get("post_processor")
    expected_single = [
        {"SpecialToken": {"id": "<s>", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
    ]
    if (
        not isinstance(post, dict)
        or post.get("type") != "TemplateProcessing"
        or not _strict_equal(post.get("single"), expected_single)
        or not isinstance(post.get("special_tokens"), dict)
        or not isinstance(post["special_tokens"].get("<s>"), dict)
        or not _strict_equal(post["special_tokens"]["<s>"].get("ids"), [config.bos_token_id])
    ):
        raise ValueError("Unsupported Video-LLaVA tokenizer post_processor")

    if len(tokens) > config.text.vocab_size:
        raise ValueError("Video-LLaVA tokenizer vocabulary exceeds text embedding rows")

    # Minimal valid prompt in runtime/plugin.cpp is "USER: <media...> ASSISTANT:" with BOS.
    framing_tokens = (
        1
        + _encode_piece_len("USER: ", at_start=True, ids=ids, special_ids=special_ids, merges=merge_rules)
        + _encode_piece_len(" ASSISTANT:", at_start=False, ids=ids, special_ids=special_ids, merges=merge_rules)
    )
    return len(tokens), framing_tokens


def validate_tokenizer(content: bytes, config: ModelConfig) -> int:
    """Validate tokenizer.json and return its total vocabulary size."""
    vocab_size, _ = inspect_tokenizer(content, config)
    return vocab_size


def prompt_framing_tokens(content: bytes, config: ModelConfig) -> int:
    """Return exact non-media token count for a minimal USER/ASSISTANT prompt."""
    _, framing_tokens = inspect_tokenizer(content, config)
    return framing_tokens
