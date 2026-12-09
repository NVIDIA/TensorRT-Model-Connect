# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration of the GraniteMoEShared decoder."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GraniteMoeSharedConfig:
    hidden_size: int
    intermediate_size: int
    shared_intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    num_local_experts: int
    num_experts_per_tok: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    attention_multiplier: float
    embedding_multiplier: float
    residual_multiplier: float
    logits_scaling: float
    tie_word_embeddings: bool
    eos_token_id: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim


def parse_object(source: str, label: str) -> dict:
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"{label} contains duplicate keys")
        return result

    value = json.loads(source, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def read_object(path: Path) -> dict:
    return parse_object(path.read_text(encoding="utf-8"), path.name)


def load_config(model_dir: Path) -> GraniteMoeSharedConfig:
    values = read_object(model_dir / "config.json")
    if values.get("model_type") != "granitemoeshared" or values.get("architectures") != [
        "GraniteMoeSharedForCausalLM"
    ]:
        raise ValueError("Expected GraniteMoeSharedForCausalLM metadata")
    for key, expected in (
        ("hidden_act", "silu"),
        ("attention_bias", False),
        ("rope_scaling", None),
    ):
        actual = values.get(key, expected)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"GraniteMoEShared requires {key}={expected!r}")
    if "rope_parameters" in values:
        raise ValueError("GraniteMoEShared requires the checkpoint's original default RoPE schema")

    dimensions = {}
    for key, limit in (
        ("hidden_size", 65536),
        ("intermediate_size", 65536),
        ("shared_intermediate_size", 65536),
        ("num_attention_heads", 1024),
        ("num_key_value_heads", 1024),
        ("num_hidden_layers", 256),
        ("num_local_experts", 1024),
        ("num_experts_per_tok", 1024),
        ("vocab_size", 1048576),
        ("max_position_embeddings", 131072),
    ):
        value = values.get(key)
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError(f"{key} must be an integer in [1, {limit}]")
        dimensions[key] = value
    hidden = dimensions["hidden_size"]
    heads = dimensions["num_attention_heads"]
    if hidden % (heads * 2) != 0 or heads % dimensions["num_key_value_heads"] != 0:
        raise ValueError("Attention requires even head width and evenly grouped KV heads")
    if "head_dim" in values and (
        type(values["head_dim"]) is not int or values["head_dim"] != hidden // heads
    ):
        raise ValueError("Explicit head_dim must match hidden_size / num_attention_heads")
    if dimensions["num_experts_per_tok"] > dimensions["num_local_experts"]:
        raise ValueError("GraniteMoEShared top-k exceeds the expert count")

    scales = {}
    for key in (
        "rms_norm_eps",
        "rope_theta",
        "attention_multiplier",
        "embedding_multiplier",
        "residual_multiplier",
        "logits_scaling",
    ):
        value = values.get(key)
        if (
            type(value) not in (int, float)
            or not np.finfo(np.float32).tiny <= value <= np.finfo(np.float32).max
        ):
            raise ValueError(f"{key} must be a positive, normal FP32 value")
        scales[key] = float(np.float32(value))
    if scales["rope_theta"] < 1 or not math.isfinite(1 / scales["logits_scaling"]):
        raise ValueError("Invalid RoPE base or logits divisor")

    tied = values.get("tie_word_embeddings")
    eos = values.get("eos_token_id")
    if type(tied) is not bool:
        raise ValueError("tie_word_embeddings must be a boolean")
    if type(eos) is not int or not 0 <= eos < dimensions["vocab_size"]:
        raise ValueError("eos_token_id must be a vocabulary id")
    return GraniteMoeSharedConfig(
        **dimensions, **scales, tie_word_embeddings=tied, eos_token_id=eos
    )
