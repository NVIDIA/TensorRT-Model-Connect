# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export the original SentencePiece BPE vocabulary for the native runtime."""

import json
import math


def _unique_keys(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"Duplicate ERNIE VL added token {key!r}")
        values[key] = value
    return values


def export_tokenizer(directory):
    from sentencepiece.sentencepiece_model_pb2 import ModelProto

    source = ModelProto.FromString((directory / "tokenizer.model").read_bytes())
    trainer, normalizer = source.trainer_spec, source.normalizer_spec
    if (
        trainer.model_type != trainer.BPE
        or not trainer.byte_fallback
        or trainer.treat_whitespace_as_suffix
        or normalizer.name != "identity"
        or normalizer.precompiled_charsmap
        or normalizer.add_dummy_prefix
        or normalizer.remove_extra_whitespaces
        or not normalizer.escape_whitespaces
    ):
        raise ValueError("ERNIE VL requires its byte-fallback SentencePiece BPE model")
    pieces = []
    for piece in source.pieces:
        if not piece.piece or not math.isfinite(piece.score) or piece.type not in (1, 2, 3, 4, 6):
            raise ValueError("Invalid ERNIE VL tokenizer piece")
        pieces.append((piece.piece, piece.score, piece.type))

    if len(pieces) != 100295 or len({entry[0] for entry in pieces}) != len(pieces):
        raise ValueError("Invalid ERNIE VL base vocabulary")
    byte_pieces = {text for text, _, kind in pieces if kind == 6}
    if byte_pieces != {f"<0x{value:02X}>" for value in range(256)}:
        raise ValueError("Invalid ERNIE VL byte fallback pieces")
    for token_id, token in (
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (100272, "<|end_of_sentence|>"),
        (100273, "<|begin_of_sentence|>"),
        (100281, "<think>"),
        (100282, "</think>"),
    ):
        if pieces[token_id][0] != token:
            raise ValueError(f"ERNIE VL tokenizer ID mismatch for {token}")
    added = json.loads(
        (directory / "added_tokens.json").read_text(), object_pairs_hook=_unique_keys
    )
    if (
        not isinstance(added, dict)
        or any(not token or type(index) is not int for token, index in added.items())
        or sorted(added.values()) != list(range(100295, 101310))
        or set(added).intersection(entry[0] for entry in pieces)
    ):
        raise ValueError("Invalid ERNIE VL added token IDs")
    for token, token_id in (
        ("<|IMAGE_START|>", 101304),
        ("<|IMAGE_END|>", 101305),
        ("<|VIDEO_START|>", 101306),
        ("<|VIDEO_END|>", 101307),
    ):
        if added.get(token) != token_id:
            raise ValueError(f"ERNIE VL tokenizer ID mismatch for {token}")
    return {"pieces": pieces, "added": added}
