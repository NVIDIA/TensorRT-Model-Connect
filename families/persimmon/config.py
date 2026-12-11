# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the original Persimmon causal decoder."""

from dataclasses import dataclass
import json
import math


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}")
        result[key] = value
    return result


def read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _integer(config, key, default, minimum, maximum):
    value = config.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Invalid Persimmon {key}: {value!r}")
    return value


def _number(config, key, default, minimum, maximum):
    value = config.get(key, default)
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"Invalid Persimmon {key}: {value!r}")
    return float(value)


def _fixed(config, key, expected):
    value = config.get(key, expected)
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"Unsupported Persimmon {key}: {value!r}")


@dataclass(frozen=True)
class PersimmonConfig:
    width: int
    intermediate: int
    heads: int
    layers: int
    vocab: int
    capacity: int
    bos: int
    eos: int
    eps: float
    theta: float
    rotary_width: int

    @property
    def head_dim(self):
        return self.width // self.heads

    @classmethod
    def from_json(cls, raw):
        for key, value in (
            ("model_type", "persimmon"),
            ("architectures", ["PersimmonForCausalLM"]),
            ("hidden_act", "relu2"),
            ("qk_layernorm", True),
            ("tie_word_embeddings", False),
            ("use_cache", True),
            ("rope_scaling", None),
            ("rope_parameters", None),
            ("torch_dtype", "bfloat16"),
            ("pretraining_tp", 1),
        ):
            _fixed(raw, key, value)
        width = _integer(raw, "hidden_size", 4096, 4, 8192)
        heads = _integer(raw, "num_attention_heads", 64, 1, width)
        _fixed(raw, "num_key_value_heads", heads)
        if width % heads:
            raise ValueError("Persimmon hidden_size must be divisible by num_attention_heads")
        factor = _number(raw, "partial_rotary_factor", 0.5, 0.0, 1.0)
        rotary_width = int(width // heads * factor)
        if rotary_width < 2 or rotary_width % 2:
            raise ValueError("Persimmon partial_rotary_factor must give an even rotary width")
        intermediate = _integer(raw, "intermediate_size", 16384, 1, 32768)
        layers = _integer(raw, "num_hidden_layers", 36, 1, 64)
        vocab = _integer(raw, "vocab_size", 262144, 2, 262144)
        capacity = _integer(raw, "max_position_embeddings", 16384, 4, 16384)
        bos = _integer(raw, "bos_token_id", 1, 0, vocab - 1)
        eos = _integer(raw, "eos_token_id", 2, 0, vocab - 1)
        eps = _number(raw, "layer_norm_eps", 1e-5, 1e-12, 1.0)
        theta = _number(raw, "rope_theta", 25000.0, 1.0, 1e12)
        if not math.isfinite(capacity * theta ** (-1.0 + 2.0 / rotary_width)):
            raise ValueError("Invalid Persimmon rope_theta")
        return cls(
            width, intermediate, heads, layers, vocab, capacity, bos, eos, eps, theta, rotary_width
        )
