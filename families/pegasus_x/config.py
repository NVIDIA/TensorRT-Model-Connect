# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PEGASUS-X checkpoint and static engine geometry."""

from dataclasses import dataclass

import numpy as np


_DEFAULTS = {
    "vocab_size": 96103,
    "max_position_embeddings": 16384,
    "encoder_layers": 16,
    "decoder_layers": 16,
    "encoder_ffn_dim": 4096,
    "decoder_ffn_dim": 4096,
    "encoder_attention_heads": 16,
    "decoder_attention_heads": 16,
    "d_model": 1024,
    "block_size": 512,
    "num_global_tokens": 32,
    "stagger_local_blocks": True,
    "scale_embedding": True,
    "tie_word_embeddings": True,
    "decoder_start_token_id": 0,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "forced_eos_token_id": 1,
}


@dataclass(frozen=True)
class Config:
    width: int
    vocab_size: int
    encoder_layers: int
    decoder_layers: int
    encoder_heads: int
    decoder_heads: int
    encoder_ffn: int
    decoder_ffn: int
    source_limit: int
    decoder_limit: int
    block_size: int
    global_tokens: int
    stagger_blocks: bool
    embedding_scale: float
    tied_embeddings: bool
    start_id: int
    pad_id: int
    eos_id: int
    forced_eos_id: int | None

    @property
    def source_rows(self) -> int:
        return ((self.source_limit + self.block_size - 1) // self.block_size) * self.block_size

    def stagger(self, layer: int) -> int:
        return self.block_size // 2 if self.stagger_blocks and layer % 2 else 0

    @classmethod
    def parse(
        cls, payload: dict, source_limit: int | None, generation: dict | None = None
    ) -> "Config":
        if payload.get("model_type") != "pegasus_x" or payload.get("architectures") != [
            "PegasusXForConditionalGeneration"
        ]:
            raise ValueError("Expected a PegasusXForConditionalGeneration checkpoint")
        if payload.get("activation_function") != "relu":
            raise ValueError("PEGASUS-X requires a ReLU feed-forward network")

        if generation is not None and not isinstance(generation, dict):
            raise ValueError("PEGASUS-X generation configuration must be an object")
        options = _DEFAULTS | payload
        generation = generation or {}
        for name in ("pad_token_id", "eos_token_id"):
            if name in generation and (
                type(generation[name]) is not int or generation[name] != options[name]
            ):
                raise ValueError(f"PEGASUS-X generation {name} must match the checkpoint tokenizer")
        for name in ("decoder_start_token_id", "forced_eos_token_id"):
            if name in generation:
                options[name] = generation[name]

        def integer(key: str, minimum: int, maximum: int) -> int:
            value = options[key]
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"PEGASUS-X requires {key} in [{minimum}, {maximum}]")
            return value

        def boolean(key: str) -> bool:
            value = options[key]
            if type(value) is not bool:
                raise ValueError(f"PEGASUS-X requires a boolean {key}")
            return value

        width = integer("d_model", 4, 4096)
        encoder_heads = integer("encoder_attention_heads", 1, width)
        decoder_heads = integer("decoder_attention_heads", 1, width)
        if width % 2 or width % encoder_heads or width % decoder_heads:
            raise ValueError("PEGASUS-X requires an even width divisible by both head counts")
        max_positions = integer("max_position_embeddings", 1, 16384)
        block_size = integer("block_size", 2, min(1024, max_positions))
        stagger = boolean("stagger_local_blocks")
        if stagger and block_size % 2:
            raise ValueError("Staggered blocks require an even block size")
        if source_limit is None:
            source_limit = min(1024, max_positions)
        if type(source_limit) is not int or not 1 <= source_limit <= max_positions:
            raise ValueError(f"PEGASUS-X source capacity must be in [1, {max_positions}]")

        vocab = integer("vocab_size", 3, 250000)
        return cls(
            width=width,
            vocab_size=vocab,
            encoder_layers=integer("encoder_layers", 1, 64),
            decoder_layers=integer("decoder_layers", 1, 64),
            encoder_heads=encoder_heads,
            decoder_heads=decoder_heads,
            encoder_ffn=integer("encoder_ffn_dim", 1, 16384),
            decoder_ffn=integer("decoder_ffn_dim", 1, 16384),
            source_limit=source_limit,
            decoder_limit=min(256, max_positions),
            block_size=block_size,
            global_tokens=integer("num_global_tokens", 1, 256),
            stagger_blocks=stagger,
            embedding_scale=width**0.5 if boolean("scale_embedding") else 1.0,
            tied_embeddings=boolean("tie_word_embeddings"),
            start_id=integer("decoder_start_token_id", 0, vocab - 1),
            pad_id=integer("pad_token_id", 0, vocab - 1),
            eos_id=integer("eos_token_id", 0, vocab - 1),
            forced_eos_id=(
                None
                if options["forced_eos_token_id"] is None
                else integer("forced_eos_token_id", 0, vocab - 1)
            ),
        )


def sinusoidal_positions(length: int, width: int) -> np.ndarray:
    half = width // 2
    frequencies = np.exp(np.arange(half, dtype=np.float32) * -(np.log(10000.0) / (half - 1)))
    angles = np.arange(length, dtype=np.float32)[:, None] * frequencies.astype(np.float32)
    return np.concatenate((np.sin(angles), np.cos(angles)), axis=1)
