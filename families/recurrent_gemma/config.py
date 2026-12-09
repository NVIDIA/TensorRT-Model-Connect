# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the Griffin topology in the RecurrentGemma checkpoint."""

from dataclasses import dataclass
import json
from pathlib import Path


MAX_SEQUENCE_LENGTH = 8192
_BLOCKS = ("recurrent", "recurrent", "attention")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate configuration key: {key}")
        result[key] = value
    return result


def read_object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def _integer(data, name, default, lo, hi):
    value = data.get(name, default)
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return value


def _real(data, name, default, lo, hi):
    value = data.get(name, default)
    if type(value) not in (int, float) or not lo <= value <= hi:
        raise ValueError(f"{name} must be a number in [{lo}, {hi}]")
    return float(value)


@dataclass(frozen=True)
class GemmaConfig:
    hidden: int
    intermediate: int
    query_heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    window: int
    conv_width: int
    eps: float
    soft_cap: float
    theta: float
    bos: int
    eos: int
    pad: int
    blocks: tuple[str, ...]

    @property
    def rotary_width(self) -> int:
        return self.head_dim // 2

    @classmethod
    def parse(cls, data: dict) -> "GemmaConfig":
        if data.get("model_type") != "recurrent_gemma":
            raise ValueError("model_type must be recurrent_gemma")
        hidden = _integer(data, "hidden_size", 2560, 4, 8192)
        heads = _integer(data, "num_attention_heads", 10, 1, 64)
        kv_heads = _integer(data, "num_key_value_heads", heads, 1, heads)
        head_dim = _integer(data, "head_dim", hidden // heads, 4, 512)
        intermediate = _integer(data, "intermediate_size", 7680, 2, 32768)
        count = _integer(data, "num_hidden_layers", 26, 3, 64)
        vocab = _integer(data, "vocab_size", 256000, 4, 262144)
        if heads % kv_heads:
            raise ValueError("num_key_value_heads must divide num_attention_heads")
        if heads * head_dim != hidden or head_dim % 4:
            raise ValueError(
                "head_dim must divide hidden_size into heads and be a multiple of four"
            )
        if intermediate % 2:
            raise ValueError("intermediate_size must be even")
        for name, expected in (
            ("lru_width", hidden),
            ("tie_word_embeddings", True),
            ("embeddings_scale_by_sqrt_dim", True),
            ("attention_bias", False),
            ("hidden_activation", "gelu_pytorch_tanh"),
        ):
            value = data.get(name, expected)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"{name} must be {expected!r}")
        if _real(data, "partial_rotary_factor", 0.5, 0.5, 0.5) != 0.5:
            raise ValueError("partial_rotary_factor must be one half")
        for name in ("_block_types", "block_types"):
            if data.get(name, list(_BLOCKS)) != list(_BLOCKS):
                raise ValueError(f"{name} must specify the Griffin block schedule")
        if data.get("rope_scaling") is not None or data.get("rope_parameters") is not None:
            raise ValueError("only unscaled RoPE is supported")
        bos = _integer(data, "bos_token_id", 2, 0, vocab - 1)
        eos = _integer(data, "eos_token_id", 1, 0, vocab - 1)
        pad = _integer(data, "pad_token_id", 0, 0, vocab - 1)
        if len({bos, eos, pad}) != 3:
            raise ValueError("BOS, EOS, and padding token IDs must be distinct")
        return cls(
            hidden,
            intermediate // 2,
            heads,
            kv_heads,
            head_dim,
            vocab,
            _integer(data, "attention_window_size", 2048, 1, MAX_SEQUENCE_LENGTH),
            _integer(data, "conv1d_width", 4, 2, 16),
            _real(data, "rms_norm_eps", 1e-6, 1e-30, 1),
            _real(data, "logits_soft_cap", 30.0, 1e-6, 1e5),
            _real(data, "rope_theta", 10000.0, 1, 1e9),
            bos,
            eos,
            pad,
            tuple(_BLOCKS[index % len(_BLOCKS)] for index in range(count)),
        )
