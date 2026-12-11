# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export and validate Latte's T5 tokenizer JSON for the native runtime.

The native runtime implements exactly the tokenizers JSON configuration derived
from ``spiece.model`` and ``tokenizer_config.json``: no normalizer,
``WhitespaceSplit`` followed by always-prepended splitting ``Metaspace``
(``U+2581``), a Unigram model without byte fallback, added tokens with optional
``lstrip``/``rstrip``, and ``TemplateProcessing`` appending ``</s>``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

EOS = "</s>"
PAD = "<pad>"
METASPACE = "\u2581"
MAX_PIECE_BYTES = 256


def validate_tokenizer(data: dict, vocab_limit: int) -> None:
    """Validate that the tokenizer JSON matches the native runtime contract."""
    if not isinstance(data, dict):
        raise ValueError("tokenizer JSON must be an object")
    if "version" in data and data["version"] != "1.0":
        raise ValueError(f"unsupported tokenizer version: {data.get('version')!r}")
    if "normalizer" not in data or data["normalizer"] is not None:
        raise ValueError("the Latte runtime tokenizer requires normalizer=null")
    expected_pre = {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "WhitespaceSplit"},
            {
                "type": "Metaspace",
                "replacement": METASPACE,
                "prepend_scheme": "always",
                "split": True,
            },
        ],
    }
    if data.get("pre_tokenizer") != expected_pre:
        raise ValueError(f"unsupported pre-tokenizer: {data.get('pre_tokenizer')!r}")
    post = data.get("post_processor")
    single = [
        {"Sequence": {"id": "A", "type_id": 0}},
        {"SpecialToken": {"id": EOS, "type_id": 0}},
    ]
    expected_special = {EOS: {"id": EOS, "ids": [1], "tokens": [EOS]}}
    if (
        not isinstance(post, dict)
        or post.get("type") != "TemplateProcessing"
        or post.get("single") != single
        or post.get("special_tokens") != expected_special
    ):
        raise ValueError(f"unsupported post-processor: {post!r}")
    model = data.get("model")
    if not isinstance(model, dict) or model.get("type") != "Unigram":
        raise ValueError("the Latte runtime tokenizer requires a Unigram model")
    byte_fallback = model.get("byte_fallback", False)
    if not isinstance(byte_fallback, bool) or byte_fallback:
        raise ValueError(
            f"the Latte runtime tokenizer requires byte_fallback=false, got {byte_fallback!r}"
        )
    vocab = model.get("vocab")
    if not isinstance(vocab, list) or not vocab:
        raise ValueError("tokenizer Unigram vocabulary is empty")
    if len(vocab) > vocab_limit:
        raise ValueError(
            f"tokenizer vocabulary size ({len(vocab)}) exceeds text_encoder vocab_size ({vocab_limit})"
        )
    pieces: dict[str, int] = {}
    for index, entry in enumerate(vocab):
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(f"invalid vocabulary entry at index {index}")
        piece, score = entry
        if not isinstance(piece, str) or not piece:
            raise ValueError(f"vocabulary piece at index {index} must be a non-empty string")
        if len(piece.encode("utf-8")) > MAX_PIECE_BYTES:
            raise ValueError(f"vocabulary piece exceeds {MAX_PIECE_BYTES} UTF-8 bytes")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            raise ValueError(f"vocabulary score at index {index} must be finite")
        if piece in pieces:
            raise ValueError(f"duplicate vocabulary piece {piece!r}")
        pieces[piece] = index
    unk_id = model.get("unk_id")
    if isinstance(unk_id, bool) or not isinstance(unk_id, int) or not (0 <= unk_id < len(vocab)):
        raise ValueError(f"invalid unk_id {unk_id!r}")
    if pieces.get(PAD) != 0 or pieces.get(EOS) != 1:
        raise ValueError("the T5 vocabulary must place <pad> at 0 and </s> at 1")

    added_tokens = data.get("added_tokens", [])
    if not isinstance(added_tokens, list):
        raise ValueError("added_tokens must be a list")
    seen_added: set[str] = set()
    seen_added_ids: set[int] = set()
    next_extra_id = len(vocab)
    for token in added_tokens:
        if not isinstance(token, dict):
            raise ValueError("added_tokens entry must be an object")
        content = token.get("content")
        token_id = token.get("id")
        if not isinstance(content, str) or not content:
            raise ValueError(f"added token content must be non-empty, got {content!r}")
        if len(content.encode("utf-8")) > MAX_PIECE_BYTES:
            raise ValueError(f"added token exceeds {MAX_PIECE_BYTES} UTF-8 bytes")
        if content in seen_added:
            raise ValueError(f"duplicate added token {content!r}")
        seen_added.add(content)
        if (
            isinstance(token_id, bool)
            or not isinstance(token_id, int)
            or not (0 <= token_id < vocab_limit)
        ):
            raise ValueError(f"added token {content!r} has out-of-range id {token_id!r}")
        if token_id in seen_added_ids:
            raise ValueError(f"duplicate added token id {token_id}")
        seen_added_ids.add(token_id)
        normalized = token.get("normalized", False)
        if type(normalized) is not bool or normalized:
            raise ValueError(f"added token {content!r} requires normalized=false")
        for strip_flag in ("lstrip", "rstrip", "single_word"):
            flag = token.get(strip_flag, False)
            if not isinstance(flag, bool):
                raise ValueError(f"added token {content!r}: {strip_flag}={flag!r} must be a bool")
        if token_id < len(vocab):
            if pieces.get(content) != token_id:
                raise ValueError(f"added token {content!r} id {token_id} disagrees with vocabulary")
        else:
            if token_id != next_extra_id:
                raise ValueError(
                    f"added token {content!r} id {token_id} is non-contiguous (expected {next_extra_id})"
                )
            next_extra_id += 1


def tokenizer_json(model_dir: Path, vocab_limit: int) -> bytes:
    """Serialize the checkpoint's T5 tokenizer after validating the runtime contract."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir) / "tokenizer", local_files_only=True)
    if tokenizer.split_special_tokens:
        raise ValueError("Latte native tokenizer requires split_special_tokens=False")
    if tokenizer.pad_token_id != 0:
        raise ValueError("Latte native tokenizer requires pad_token_id=0")
    if getattr(tokenizer, "padding_side", "right") != "right":
        raise ValueError(
            f"Latte native tokenizer requires padding_side='right', "
            f"got {getattr(tokenizer, 'padding_side', None)!r}"
        )
    if getattr(tokenizer, "truncation_side", "right") != "right":
        raise ValueError(
            f"Latte native tokenizer requires truncation_side='right', "
            f"got {getattr(tokenizer, 'truncation_side', None)!r}"
        )
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("the Latte tokenizer must load as a tokenizers-backed T5 tokenizer")
    data = json.loads(backend.to_str())
    validate_tokenizer(data, vocab_limit)
    return json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
