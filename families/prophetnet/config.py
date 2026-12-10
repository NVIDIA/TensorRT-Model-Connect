# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the topology and positional limits of a ProphetNet checkpoint."""

import math
from dataclasses import dataclass

import numpy as np


def relative_bucket(distance: int, buckets: int, max_distance: int) -> int:
    distance = max(distance, 0)
    exact = buckets // 2
    if distance < exact:
        return distance
    if distance >= max_distance:
        return buckets - 1
    numerator = np.log(np.float32(distance) / np.float32(exact))
    denominator = np.float32(math.log(max_distance / exact))
    scaled = numerator / denominator * np.float32(buckets - exact)
    return min(buckets - 1, int(np.float32(exact) + scaled))


@dataclass(frozen=True)
class Config:
    width: int
    encoder_ffn: int
    decoder_ffn: int
    encoder_layers: int
    decoder_layers: int
    encoder_heads: int
    decoder_heads: int
    vocab: int
    positions: int
    capacity: int
    buckets: int
    max_distance: int
    ngram: int
    pad: int
    eos: int
    decoder_start: int

    @classmethod
    def parse(cls, raw: dict, capacity: int | None) -> "Config":
        if (
            raw.get("model_type") != "prophetnet"
            or raw.get("architectures") != ["ProphetNetForConditionalGeneration"]
            or raw.get("activation_function", "gelu") != "gelu"
            or raw.get("is_encoder_decoder", True) is not True
            or raw.get("add_cross_attention", True) is not True
            or raw.get("tie_word_embeddings", True) is not True
        ):
            raise ValueError("Expected a tied, GELU ProphetNet conditional-generation checkpoint")

        def integer(name: str, default: int, minimum: int, maximum: int) -> int:
            value = raw.get(name, default)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
            return value

        positions = integer("max_position_embeddings", 512, 4, 512)
        vocab = integer("vocab_size", 30522, 4, 65536)
        pad = integer("pad_token_id", 0, 0, 0)
        # The main stream starts at pad+1 and prediction reads the next position.
        limit = positions - pad - 2
        capacity = limit if capacity is None else capacity
        if type(capacity) is not int or not 1 <= capacity <= limit:
            raise ValueError(f"max_sequence_length must be in [1, {limit}]")

        width = integer("hidden_size", 1024, 1, 1024)
        encoder_heads = integer("num_encoder_attention_heads", 16, 1, 16)
        decoder_heads = integer("num_decoder_attention_heads", 16, 1, 16)
        if width % encoder_heads or width % decoder_heads:
            raise ValueError("hidden_size must be divisible by each attention head count")
        buckets = integer("num_buckets", 32, 2, 32)
        return cls(
            width=width,
            encoder_ffn=integer("encoder_ffn_dim", 4096, 1, 4096),
            decoder_ffn=integer("decoder_ffn_dim", 4096, 1, 4096),
            encoder_layers=integer("num_encoder_layers", 12, 1, 12),
            decoder_layers=integer("num_decoder_layers", 12, 1, 12),
            encoder_heads=encoder_heads,
            decoder_heads=decoder_heads,
            vocab=vocab,
            positions=positions,
            capacity=capacity,
            buckets=buckets,
            max_distance=integer("relative_max_distance", 128, buckets // 2 + 1, 512),
            ngram=integer("ngram", 2, 1, 2),
            pad=pad,
            eos=integer("eos_token_id", 2, 1, vocab - 1),
            decoder_start=integer("decoder_start_token_id", 0, 0, vocab - 1),
        )
