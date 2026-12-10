# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train small, ordinary SentencePiece models for the loader tests."""

import io
import subprocess
import sys


def _train(normalization_rule):
    from sentencepiece import SentencePieceTrainer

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
    return buffer.getvalue()


def train_model(normalization_rule):
    from sentencepiece import sentencepiece_model_pb2

    payload = subprocess.check_output(
        [sys.executable, __file__, normalization_rule],
        timeout=20,
    )
    return sentencepiece_model_pb2.ModelProto.FromString(payload)


if __name__ == "__main__":
    sys.stdout.buffer.write(_train(sys.argv[1]))
