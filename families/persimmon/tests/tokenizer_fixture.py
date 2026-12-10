# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train small, ordinary SentencePiece models for the loader tests."""

import io


def train_model(normalization_rule):
    from sentencepiece import SentencePieceTrainer, sentencepiece_model_pb2

    buffer = io.BytesIO()
    SentencePieceTrainer.train(
        sentence_iterator=iter(["the capital of France is Paris", "Paris is a capital"]),
        model_writer=buffer,
        vocab_size=32,
        hard_vocab_limit=False,
        normalization_rule_name=normalization_rule,
        user_defined_symbols=["|ENDOFTEXT|"],
        minloglevel=2,
    )
    return sentencepiece_model_pb2.ModelProto.FromString(buffer.getvalue())
