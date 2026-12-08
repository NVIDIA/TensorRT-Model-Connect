# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack the checkpoint's slow CTRL tokenizer for the family-owned runtime."""

from __future__ import annotations

import json
from pathlib import Path

from .config import parse_json_object


def _valid_token(token: str) -> bool:
    return (
        "\0" not in token
        and not any(0xD800 <= ord(char) <= 0xDFFF for char in token)
    )


def tokenizer_bytes(model_dir: Path, vocab_size: int) -> bytes:
    vocab_path = model_dir / "vocab.json"
    vocab = parse_json_object(vocab_path.read_bytes(), vocab_path.name)
    if (
        len(vocab) != vocab_size
        or "<unk>" not in vocab
        or any(not _valid_token(token) for token in vocab)
        or any(type(index) is not int or not 0 <= index < vocab_size for index in vocab.values())
        or len(set(vocab.values())) != vocab_size
    ):
        raise ValueError("CTRL vocabulary must cover all model IDs and contain <unk>")

    lines = (model_dir / "merges.txt").read_bytes().decode("utf-8").split("\n")
    if lines[0].rstrip("\r") != "#version: 0.1" or lines[-1]:
        raise ValueError("CTRL merges must have a BPE version header and a final newline")
    ranks = {}
    for rank, line in enumerate(lines[1:-1]):
        pair = tuple(line.split())
        # The published merges include non-pair records that never match a BPE pair.
        # CTRLTokenizer's dict keeps the last rank for any repeated pair.
        if len(pair) != 2:
            continue
        if any(not token or not _valid_token(token) for token in pair):
            raise ValueError("CTRL merge has an invalid symbol")
        ranks[pair] = rank
    merges = sorted(ranks, key=ranks.__getitem__)

    return json.dumps(
        {"format": "ctrl-bpe-v1", "vocab": vocab, "merges": merges},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
