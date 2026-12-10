# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry for the NoPE Olmo Hybrid decoder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"


def read_json(path: Path) -> dict:
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"{path.name} repeats key {key!r}")
            result[key] = value
        return result

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return data


def _int(data: dict, name: str, low: int = 1, high: int = 2**31 - 1) -> int:
    value = data.get(name)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Olmo Hybrid {name} must be an integer in [{low}, {high}]")
    return value


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float
    eos_token_id: int
    num_attention_heads: int
    linear_heads: int
    key_dim: int
    value_dim: int
    kernel_size: int
    scale_beta: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_width(self) -> int:
        return self.hidden_size

    @property
    def key_width(self) -> int:
        return self.linear_heads * self.key_dim

    @property
    def value_width(self) -> int:
        return self.linear_heads * self.value_dim

    @property
    def recurrent_shape(self) -> tuple[int, int, int]:
        return self.linear_heads, self.key_dim, self.value_dim

    @property
    def conv_width(self) -> int:
        return 2 * self.key_width + self.value_width

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        if data.get("model_type") != "olmo_hybrid" or data.get("architectures") != ["OlmoHybridForCausalLM"]:
            raise ValueError("Expected OlmoHybridForCausalLM checkpoint metadata")
        if data.get("attention_bias") is not False or data.get("tie_word_embeddings") is not False:
            raise ValueError("Olmo Hybrid requires bias-free projections and untied embeddings")
        dropout = data.get("attention_dropout")
        if data.get("hidden_act") != "silu" or type(dropout) not in (int, float) or dropout != 0.0:
            raise ValueError("Expected SiLU and zero attention dropout")
        if data.get("rope_parameters") != {"rope_theta": None} or data.get("rope_theta") is not None:
            raise ValueError("Olmo Hybrid requires NoPE")
        if data.get("bos_token_id") is not None:
            raise ValueError("Olmo Hybrid does not add a BOS token")
        hidden = _int(data, "hidden_size", high=16384)
        heads = _int(data, "num_attention_heads", high=hidden)
        kv_heads = _int(data, "num_key_value_heads", high=heads)
        if hidden % heads or kv_heads != heads:
            raise ValueError("Olmo Hybrid requires full multihead attention")
        if "head_dim" in data and _int(data, "head_dim") != hidden // heads:
            raise ValueError("Olmo Hybrid head_dim disagrees with hidden_size / num_attention_heads")
        key_heads = _int(data, "linear_num_key_heads", high=128)
        value_heads = _int(data, "linear_num_value_heads", high=128)
        if key_heads != value_heads:
            raise ValueError("Olmo Hybrid requires matching linear key and value head counts")
        layers = data.get("layer_types")
        if (
            not isinstance(layers, list)
            or len(layers) != _int(data, "num_hidden_layers", high=128)
            or any(kind not in (LINEAR_ATTENTION, FULL_ATTENTION) for kind in layers)
            or LINEAR_ATTENTION not in layers
            or FULL_ATTENTION not in layers
        ):
            raise ValueError("Olmo Hybrid requires a mixture of linear and full attention layers")
        epsilon = data.get("rms_norm_eps")
        if type(epsilon) not in (float, int) or not np.finfo(np.float32).tiny <= epsilon <= 1.0:
            raise ValueError("Olmo Hybrid rms_norm_eps must be a positive finite float32 epsilon")
        negative_eigenvalues = data.get("linear_allow_neg_eigval")
        if type(negative_eigenvalues) is not bool:
            raise ValueError("Olmo Hybrid linear_allow_neg_eigval must be boolean")
        vocab = _int(data, "vocab_size", high=262144)
        return cls(
            hidden,
            _int(data, "intermediate_size", high=65536),
            vocab,
            _int(data, "max_position_embeddings", high=65536),
            tuple(layers),
            float(epsilon),
            _int(data, "eos_token_id", 0, vocab - 1),
            heads,
            value_heads,
            _int(data, "linear_key_head_dim", high=256),
            _int(data, "linear_value_head_dim", high=512),
            _int(data, "linear_conv_kernel_dim", 2, 8),
            negative_eigenvalues,
        )
