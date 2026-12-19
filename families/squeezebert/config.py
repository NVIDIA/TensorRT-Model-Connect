# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve and validate the SqueezeBERT encoder topology."""

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    vocab_size: int = 30522
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 512
    type_vocab_size: int = 2
    pad_token_id: int = 0
    embedding_size: int = 768
    q_groups: int = 4
    k_groups: int = 4
    v_groups: int = 4
    post_attention_groups: int = 1
    intermediate_groups: int = 4
    output_groups: int = 4
    layer_norm_eps: float = 1e-12

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        if not isinstance(data, dict) or data.get("model_type") != "squeezebert":
            raise ValueError("expected a SqueezeBERT model_type")
        if data.get("hidden_act", "gelu") != "gelu":
            raise ValueError("SqueezeBERT requires exact GELU")
        values = {
            field.name: _field_value(data, field.name, field.default) for field in fields(cls)
        }
        config = cls(**values)
        config._validate_layout()
        return config

    def _validate_layout(self) -> None:
        if self.hidden_size != self.embedding_size:
            raise ValueError("embedding_size must equal hidden_size")
        if self.pad_token_id >= self.vocab_size:
            raise ValueError("pad_token_id is outside the vocabulary")
        if self.max_position_embeddings < 2:
            raise ValueError("max_position_embeddings must leave room for special tokens")
        for width, divisors in [
            (
                self.hidden_size,
                (
                    self.num_attention_heads,
                    self.q_groups,
                    self.k_groups,
                    self.v_groups,
                    self.post_attention_groups,
                    self.intermediate_groups,
                    self.output_groups,
                ),
            ),
            (self.intermediate_size, (self.intermediate_groups, self.output_groups)),
        ]:
            if any(width % divisor for divisor in divisors):
                raise ValueError(
                    "attention heads and convolution groups must divide their channels"
                )

    @classmethod
    def read(cls, path: Path) -> "Config":
        return cls.from_dict(
            json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        )


def _field_value(data: dict, name: str, default: int | float) -> int | float:
    value = data.get(name, default)
    if name == "layer_norm_eps":
        if type(value) not in {int, float} or not 2**-126 <= value <= 1:
            raise ValueError("layer_norm_eps must be positive and representable in float32")
        return float(value)
    minimum = 0 if name == "pad_token_id" else 1
    if type(value) is not int or not minimum <= value <= 2**31 - 1:
        raise ValueError(f"{name} must be an integer in [{minimum}, 2147483647]")
    return value


def _unique(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate key in SqueezeBERT configuration")
    return value
