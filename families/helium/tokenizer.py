# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the checkpoint's Unigram pipeline before packaging its native vocabulary."""

import math

from .config import parse_json


def tokenizer_asset(payload: bytes, vocab_size: int) -> dict:
    data = parse_json(payload, "tokenizer.json")
    if data.get("version") != "1.0" or "truncation" not in data or data["truncation"] is not None:
        raise ValueError("Helium requires tokenizer.json version 1.0 without truncation")
    padding = data.get("padding")
    if padding is not None and (
        not isinstance(padding, dict)
        or padding.get("strategy") != "BatchLongest"
        or padding.get("pad_to_multiple_of") is not None
    ):
        raise ValueError("Unsupported Helium tokenizer padding for a single prompt")
    if data.get("normalizer") != {
        "type": "Sequence",
        "normalizers": [
            {"type": "Prepend", "prepend": " "},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        ],
    } or data.get("pre_tokenizer") != {
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {"String": "\n"},
                "behavior": "Contiguous",
                "invert": False,
            }
        ],
    }:
        raise ValueError("Unsupported Helium tokenizer normalization or splitting")
    if data.get("decoder") != {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ],
    }:
        raise ValueError("Unsupported Helium tokenizer decoder")

    def bos():
        return {"SpecialToken": {"id": "<s>", "type_id": 0}}

    def sequence(name):
        return {"Sequence": {"id": name, "type_id": 0}}

    if data.get("post_processor") != {
        "type": "TemplateProcessing",
        "single": [bos(), sequence("A")],
        "pair": [bos(), sequence("A"), bos(), sequence("B")],
        "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}},
    }:
        raise ValueError("Unsupported Helium tokenizer BOS template")

    model = data.get("model")
    if (
        not isinstance(model, dict)
        or model.keys() != {"type", "unk_id", "byte_fallback", "vocab"}
        or model["type"] != "Unigram"
        or type(model["unk_id"]) is not int
        or model["unk_id"] != 0
        or model["byte_fallback"] is not True
    ):
        raise ValueError("Helium requires a byte-fallback Unigram vocabulary")
    vocab = model["vocab"]
    if not isinstance(vocab, list) or len(vocab) != vocab_size:
        raise ValueError("Helium vocabulary must cover every embedding row")
    pieces = set()
    for row in vocab:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("Invalid Helium vocabulary row")
        piece, score = row
        if (
            not isinstance(piece, str)
            or not 1 <= len(piece.encode("utf-8")) <= 128
            or piece in pieces
            or type(score) not in (int, float)
            or not -1000 <= score <= 1000
            or not math.isfinite(score)
        ):
            raise ValueError("Invalid Helium vocabulary piece or score")
        pieces.add(piece)
    if [row[0] for row in vocab[:4]] != ["<unk>", "<s>", "</s>", "<pad>"]:
        raise ValueError("Unexpected Helium reserved token IDs")
    if any(f"<0x{value:02X}>" not in pieces for value in range(256) if value != 10):
        raise ValueError("Helium requires every byte-fallback token except LF")

    added = data.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("Missing Helium added tokens")
    ids = set()
    controls = []
    for token in added:
        if not isinstance(token, dict):
            raise ValueError("Invalid Helium added token")
        token_id = token.get("id")
        if type(token_id) is not int or not 0 <= token_id < vocab_size or token_id in ids:
            raise ValueError("Invalid Helium added token ID")
        piece = vocab[token_id][0]
        if (
            token.get("content") != piece
            or any(token.get(key) is not False for key in ("normalized", "lstrip", "rstrip"))
            or token.get("single_word") is not (piece != "\n")
            or token.get("special") is not (token_id in (1, 2, 3))
            or (piece != "\n" and not (piece.startswith("<") and piece.endswith(">")))
        ):
            raise ValueError("Unsupported Helium added token flags or spelling")
        ids.add(token_id)
        controls.append(token_id)
    if not {1, 2, 3}.issubset(ids) or not any(vocab[i][0] == "\n" for i in ids):
        raise ValueError("Helium added tokens must include BOS, EOS, PAD and LF")
    return {"pieces": vocab, "added_ids": controls}
