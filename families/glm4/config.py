# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture fields for the dense GLM4 causal decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .checkpoint_json import decode_object


@dataclass(frozen=True)
class Glm4Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    rotary_dim: int
    eos_token_ids: tuple[int, ...]

    @property
    def attention_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim


def _positive_int(raw: dict, name: str) -> int:
    value = raw.get(name)
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise ValueError(f"GLM4 {name} must be a positive int32")
    return value


def _positive_number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not float.fromhex("0x1p-126") <= value <= 3.4028235e38:
        raise ValueError(f"GLM4 {name} must be finite, positive and normal in FP32")
    return float(value)


def load_config(model_dir: Path) -> Glm4Config:
    raw = decode_object((model_dir / "config.json").read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or raw.get("model_type") != "glm4"
        or raw.get("architectures") != ["Glm4ForCausalLM"]
    ):
        raise ValueError("GLM4 requires a Glm4ForCausalLM checkpoint")
    if (
        raw.get("hidden_act", "silu") != "silu"
        or raw.get("attention_bias", True) is not False
        or raw.get("tie_word_embeddings", False) is not False
    ):
        raise ValueError("GLM4 requires SiLU with bias-free attention and untied embeddings")

    width = _positive_int(raw, "hidden_size")
    heads = _positive_int(raw, "num_attention_heads")
    kv_heads = _positive_int(raw, "num_key_value_heads")
    head_dim = _positive_int(raw, "head_dim")
    if heads % kv_heads or heads * head_dim != width:
        raise ValueError("GLM4 attention head geometry is invalid")

    rope = raw.get("rope_parameters")
    if rope is None:
        rope = raw.get("rope_scaling")
    if rope is None:
        rope = {}
    if (
        not isinstance(rope, dict)
        or rope.get("rope_type", rope.get("type", "default")) != "default"
    ):
        raise ValueError("GLM4 supports default RoPE")
    theta = _positive_number(rope.get("rope_theta", raw.get("rope_theta", 10000.0)), "rope_theta")
    fraction = _positive_number(
        rope.get("partial_rotary_factor", raw.get("partial_rotary_factor", 0.5)),
        "partial_rotary_factor",
    )
    dimensions = fraction * head_dim
    if fraction > 1 or not math.isfinite(dimensions) or dimensions % 2:
        raise ValueError("GLM4 rotary dimension must be even and within head_dim")

    vocab = _positive_int(raw, "vocab_size")
    eos = raw.get("eos_token_id")
    if type(eos) is int:
        eos = [eos]
    if (
        not isinstance(eos, list)
        or not eos
        or len(eos) > vocab
        or any(type(token) is not int or not 0 <= token < vocab for token in eos)
        or len(set(eos)) != len(eos)
    ):
        raise ValueError("GLM4 eos_token_id must identify distinct vocabulary entries")

    return Glm4Config(
        vocab_size=vocab,
        hidden_size=width,
        intermediate_size=_positive_int(raw, "intermediate_size"),
        num_hidden_layers=_positive_int(raw, "num_hidden_layers"),
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        max_position_embeddings=_positive_int(raw, "max_position_embeddings"),
        rms_norm_eps=_positive_number(raw.get("rms_norm_eps", 1.5625e-7), "rms_norm_eps"),
        rope_theta=theta,
        rotary_dim=int(dimensions),
        eos_token_ids=tuple(eos),
    )
