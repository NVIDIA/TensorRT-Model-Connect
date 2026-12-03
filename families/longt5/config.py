# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geometry and generation limits of the supported transient-global checkpoint."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


_LOCAL_BLOCK = 128
_MAX_SOURCE = 4096
_MAX_TARGET = 1024


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate LongT5 configuration field: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class LongT5Config:
    hidden: int = 768
    head_dim: int = 64
    ffn: int = 2048
    heads: int = 12
    encoder_layers: int = 12
    decoder_layers: int = 12
    vocab: int = 32128
    local_block_size: int = _LOCAL_BLOCK
    global_block_size: int = 16
    buckets: int = 32
    bucket_distance: int = 128
    decoder_start: int = 0
    eos: int = 1
    pad: int = 0
    epsilon: float = 1e-6

    @property
    def attention_width(self) -> int:
        return self.heads * self.head_dim

    @classmethod
    def from_directory(cls, directory: Path) -> LongT5Config:
        raw = json.loads(
            (directory / "config.json").read_text(encoding="utf-8"),
            object_pairs_hook=_unique_fields,
        )
        if not isinstance(raw, dict):
            raise ValueError("LongT5 config.json must contain an object")
        config = cls()
        required = {
            "architectures": ["LongT5ForConditionalGeneration"],
            "model_type": "longt5",
            "is_encoder_decoder": True,
            "encoder_attention_type": "transient-global",
            "feed_forward_proj": "gated-gelu",
            "dense_act_fn": "gelu_new",
            "is_gated_act": True,
            "tie_word_embeddings": False,
            "d_model": config.hidden,
            "d_ff": config.ffn,
            "d_kv": config.head_dim,
            "num_heads": config.heads,
            "num_layers": config.encoder_layers,
            "num_decoder_layers": config.decoder_layers,
            "vocab_size": config.vocab,
            "local_radius": config.local_block_size - 1,
            "global_block_size": config.global_block_size,
            "relative_attention_num_buckets": config.buckets,
            "relative_attention_max_distance": config.bucket_distance,
            "decoder_start_token_id": config.decoder_start,
            "eos_token_id": config.eos,
            "pad_token_id": config.pad,
        }
        for key, expected in required.items():
            value = raw.get(key)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"LongT5 requires {key}={expected!r}, got {value!r}")
        epsilon = raw.get("layer_norm_epsilon")
        if type(epsilon) not in (int, float) or epsilon != config.epsilon:
            raise ValueError(f"LongT5 requires layer_norm_epsilon={config.epsilon}")

        generation = directory / "generation_config.json"
        if generation.is_file():
            tokens = json.loads(
                generation.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
            )
            if not isinstance(tokens, dict):
                raise ValueError("LongT5 generation_config.json must contain an object")
            for key in ("decoder_start_token_id", "eos_token_id", "pad_token_id"):
                value = tokens.get(key, required[key])
                if type(value) is not int or value != required[key]:
                    raise ValueError(f"LongT5 generation config has an incompatible {key}")
        return config


def sequence_limits(requested: int | None) -> tuple[int, int, int]:
    source_limit = _MAX_SOURCE if requested is None else requested
    if type(source_limit) is not int or not 1 <= source_limit <= _MAX_SOURCE:
        raise ValueError(f"LongT5 max_sequence_length must be an integer in [1, {_MAX_SOURCE}]")
    source_slots = math.ceil(source_limit / _LOCAL_BLOCK) * _LOCAL_BLOCK
    return source_limit, source_slots, min(source_limit, _MAX_TARGET)
