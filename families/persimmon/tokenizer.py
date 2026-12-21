# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original Persimmon SentencePiece serialization."""

_MAX_MODEL_BYTES = 16 * 1024 * 1024


def read_tokenizer(path, config):
    with path.open("rb") as source:
        encoded = source.read(_MAX_MODEL_BYTES + 1)
    if not 0 < len(encoded) <= _MAX_MODEL_BYTES:
        raise ValueError("Invalid Persimmon tokenizer file size")

    from sentencepiece import SentencePieceProcessor, sentencepiece_model_pb2

    model = sentencepiece_model_pb2.ModelProto.FromString(encoded)
    if model.normalizer_spec.precompiled_charsmap or model.denormalizer_spec.precompiled_charsmap:
        raise ValueError("Persimmon does not support precompiled normalization")

    if (
        len(model.pieces) != config.vocab
        or model.trainer_spec.unk_id != 0
        or model.pieces[0].type != sentencepiece_model_pb2.ModelProto.SentencePiece.UNKNOWN
        or model.pieces[0].piece != "<unk>"
        or config.bos != config.eos
        or not 0 < config.bos < config.vocab
        or model.pieces[config.bos].piece != "|ENDOFTEXT|"
    ):
        raise ValueError(
            "Persimmon SentencePiece vocabulary or special-token IDs differ from the model"
        )
    if any(len(piece.piece.encode("utf-8")) > 256 for piece in model.pieces):
        raise ValueError("Persimmon SentencePiece piece exceeds its native input bound")
    # Emit the supported fields in canonical wire form for the native loader.
    model.DiscardUnknownFields()
    normalized = model.SerializeToString()
    if SentencePieceProcessor(model_proto=normalized).unk_id() != 0:
        raise ValueError("Invalid Persimmon SentencePiece special-token IDs")
    return normalized
