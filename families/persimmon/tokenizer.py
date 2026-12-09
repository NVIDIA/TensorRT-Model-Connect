# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original Persimmon SentencePiece serialization."""

_MAX_MODEL_BYTES = 16 * 1024 * 1024


def read_tokenizer(path, config):
    with path.open("rb") as source:
        encoded = source.read(_MAX_MODEL_BYTES + 1)
    if not 0 < len(encoded) <= _MAX_MODEL_BYTES:
        raise ValueError("Invalid Persimmon tokenizer file size")

    from sentencepiece import SentencePieceProcessor

    tokenizer = SentencePieceProcessor(model_proto=encoded)
    if (
        tokenizer.get_piece_size() != config.vocab
        or tokenizer.unk_id() != 0
        or tokenizer.id_to_piece(0) != "<unk>"
        or config.bos != config.eos
        or tokenizer.id_to_piece(config.bos) != "|ENDOFTEXT|"
    ):
        raise ValueError(
            "Persimmon SentencePiece vocabulary or special-token IDs differ from the model"
        )
    if (
        max(
            len(piece.encode("utf-8"))
            for piece in (tokenizer.id_to_piece(index) for index in range(config.vocab))
        )
        > 256
    ):
        raise ValueError("Persimmon SentencePiece piece exceeds its native input bound")
    return encoded
