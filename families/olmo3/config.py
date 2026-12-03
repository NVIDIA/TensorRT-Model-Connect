# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry and YaRN parameters for the Olmo 3 decoder."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"
_MAX_INT = 2**31 - 1


def read_json(path: Path) -> dict:
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"{path.name} repeats key {key!r}")
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return value


def _integer(data: dict, key: str, minimum: int = 1, maximum: int = _MAX_INT) -> int:
    value = data.get(key)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Olmo 3 {key} must be an integer in [{minimum}, {maximum}]")
    return value


def _number(data: dict, key: str, minimum: float = np.finfo(np.float32).tiny) -> float:
    value = data.get(key)
    if type(value) not in (int, float) or not minimum <= value <= np.finfo(np.float32).max:
        raise ValueError(f"Olmo 3 {key} must be a finite float32 value >= {minimum}")
    return float(value)


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    max_position_embeddings: int
    sliding_window: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float
    eos_token_id: int
    pad_token_id: int
    rope_theta: float
    rope_factor: float
    attention_factor: float
    beta_fast: float
    beta_slow: float
    original_max_position_embeddings: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        if data.get("model_type") != "olmo3" or data.get("architectures") != ["Olmo3ForCausalLM"]:
            raise ValueError("Expected Olmo3ForCausalLM checkpoint metadata")
        if data.get("attention_bias") is not False or data.get("tie_word_embeddings") is not False:
            raise ValueError("Olmo 3 requires bias-free projections and untied embeddings")
        if data.get("hidden_act") != "silu":
            raise ValueError("Olmo 3 requires SiLU")
        hidden = _integer(data, "hidden_size")
        heads = _integer(data, "num_attention_heads")
        kv_heads = _integer(data, "num_key_value_heads")
        head_dim, tail = divmod(hidden, heads)
        if tail or not head_dim or head_dim % 2 or heads % kv_heads:
            raise ValueError("Olmo 3 attention requires even head dimensions and integral KV groups")
        if "head_dim" in data and _integer(data, "head_dim") != head_dim:
            raise ValueError("Olmo 3 head_dim disagrees with hidden_size / num_attention_heads")
        num_layers = _integer(data, "num_hidden_layers")
        layers = data.get("layer_types")
        if not isinstance(layers, list) or len(layers) != num_layers or any(
            kind not in (SLIDING_ATTENTION, FULL_ATTENTION) for kind in layers
        ):
            raise ValueError("Olmo 3 requires one supported attention type per decoder layer")
        positions = _integer(data, "max_position_embeddings", maximum=65536)
        vocab = _integer(data, "vocab_size")
        rope = data.get("rope_scaling")
        if not isinstance(rope, dict) or rope.get("rope_type") != "yarn":
            raise ValueError("Olmo 3 requires YaRN rope_scaling")
        supported = {
            "rope_type", "factor", "attention_factor", "beta_fast", "beta_slow",
            "original_max_position_embeddings", "truncate",
        }
        if unknown := rope.keys() - supported:
            raise ValueError(f"Olmo 3 does not support YaRN keys {sorted(unknown)}")
        if "truncate" in rope and rope["truncate"] is not True:
            raise ValueError("Olmo 3 requires truncated YaRN correction dimensions")
        beta_fast = _number(rope, "beta_fast")
        beta_slow = _number(rope, "beta_slow")
        if beta_fast < beta_slow:
            raise ValueError("Olmo 3 YaRN requires beta_fast >= beta_slow")
        factor = _number(rope, "factor", 1.0)
        theta = _number(data, "rope_theta", minimum=1.0)
        if theta == 1.0:
            raise ValueError("Olmo 3 rope_theta must be greater than one")
        if factor > np.finfo(np.float32).max / theta:
            raise ValueError("Olmo 3 YaRN interpolation frequency denominator overflows float32")
        return cls(
            hidden, _integer(data, "intermediate_size"), vocab, heads, kv_heads, num_layers,
            positions, _integer(data, "sliding_window", maximum=positions), tuple(layers),
            _number(data, "rms_norm_eps"), _integer(data, "eos_token_id", 0, vocab - 1),
            _integer(data, "pad_token_id", 0, vocab - 1), theta, factor,
            _number(rope, "attention_factor") if "attention_factor" in rope else 1 + 0.1 * math.log(factor),
            beta_fast, beta_slow, _integer(rope, "original_max_position_embeddings", maximum=positions),
        )
