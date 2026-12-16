# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for dense Granite 4.0 hybrid decoders without RoPE."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HybridConfig:
    layer_types: tuple[str, ...]
    hidden_size: int
    shared_intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    vocab_size: int
    eos_token_id: int
    mamba_expand: int
    mamba_n_heads: int
    mamba_d_head: int
    mamba_d_state: int
    mamba_d_conv: int
    rms_norm_eps: float
    attention_multiplier: float
    embedding_multiplier: float
    residual_multiplier: float
    logits_scaling: float

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def mamba_inner(self) -> int:
        return self.hidden_size * self.mamba_expand

    @property
    def conv_width(self) -> int:
        return self.mamba_inner + 2 * self.mamba_d_state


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


def _bounded_int(key: str, value, minimum: int, limit: int) -> int:
    if type(value) is not int or not minimum <= value <= limit:
        raise ValueError(f"{key} must be an integer in [{minimum}, {limit}]")
    return value


def parse_config(values: dict) -> HybridConfig:
    if values.get("model_type") != "granitemoehybrid" or values.get("architectures") != [
        "GraniteMoeHybridForCausalLM"
    ]:
        raise ValueError("Expected GraniteMoeHybridForCausalLM metadata")
    for key, default, supported in (
        ("hidden_act", "silu", "silu"),
        ("num_local_experts", 8, 0),
        ("num_experts_per_tok", 2, 0),
        ("attention_bias", False, False),
        ("mamba_conv_bias", True, True),
        ("mamba_proj_bias", False, False),
        ("mamba_n_groups", 1, 1),
        ("tie_word_embeddings", False, True),
        ("output_router_logits", False, False),
        ("normalization_function", "rmsnorm", "rmsnorm"),
    ):
        value = values.get(key, default)
        if type(value) is not type(supported) or value != supported:
            raise ValueError(f"Granite 4.0 Hybrid requires {key}={supported!r}")
    if values.get("position_embedding_type") not in (None, "nope"):
        raise ValueError("Granite 4.0 Hybrid requires attention without positional embeddings")

    time_step_limit = values.get("time_step_limit", [0.0, float("inf")])
    if (
        not isinstance(time_step_limit, list)
        or len(time_step_limit) != 2
        or any(type(bound) not in (int, float) for bound in time_step_limit)
        or time_step_limit != [0.0, float("inf")]
    ):
        raise ValueError("Granite 4.0 Hybrid requires an unbounded time_step_limit")

    # Dimensions default to GraniteMoeHybridConfig in Transformers 5.2.0.
    dimensions = {}
    for key, default, minimum, limit in (
        ("hidden_size", 4096, 1, 4096),
        ("shared_intermediate_size", 1024, 1, 16384),
        ("num_attention_heads", 32, 1, 128),
        ("max_position_embeddings", 2048, 1, 32768),
        ("vocab_size", 32000, 256, 1048576),
        ("mamba_expand", 2, 1, 8),
        ("mamba_n_heads", 128, 1, 256),
        ("mamba_d_state", 256, 1, 256),
        ("mamba_d_conv", 4, 2, 16),
    ):
        dimensions[key] = _bounded_int(key, values.get(key, default), minimum, limit)
    heads = dimensions["num_attention_heads"]
    hidden = dimensions["hidden_size"]
    kv_heads = values.get("num_key_value_heads")
    kv_heads = _bounded_int("num_key_value_heads", heads if kv_heads is None else kv_heads, 1, 128)
    dimensions["num_key_value_heads"] = kv_heads
    if hidden % heads or heads % kv_heads:
        raise ValueError("Attention requires evenly grouped KV heads of equal width")

    mamba_inner = hidden * dimensions["mamba_expand"]
    mamba_heads = dimensions["mamba_n_heads"]
    mamba_width = values.get("mamba_d_head", "auto")
    if mamba_width == "auto":
        mamba_width = mamba_inner // mamba_heads
    dimensions["mamba_d_head"] = _bounded_int("mamba_d_head", mamba_width, 1, 256)
    if mamba_inner != mamba_heads * dimensions["mamba_d_head"]:
        raise ValueError("Mamba head dimensions must match the expanded hidden width")

    layer_types = values.get("layer_types")
    count = values.get("num_hidden_layers", 32)
    if (
        type(count) is not int
        or not 2 <= count <= 64
        or not isinstance(layer_types, list)
        or len(layer_types) != count
        or not all(isinstance(kind, str) for kind in layer_types)
        or set(layer_types) != {"mamba", "attention"}
    ):
        raise ValueError("layer_types must declare the attention and Mamba layer order")

    scales = {}
    for key, default in (
        ("rms_norm_eps", 1e-6),
        ("attention_multiplier", 1.0),
        ("embedding_multiplier", 1.0),
        ("residual_multiplier", 1.0),
        ("logits_scaling", 1.0),
    ):
        value = values.get(key, default)
        if type(value) not in (int, float) or not 1.17549435e-38 <= value <= 3.40282346e38:
            raise ValueError(f"{key} must be positive and normal in FP32")
        scales[key] = float(value)
    eos = values.get("eos_token_id", 2)
    if type(eos) is not int or not 0 <= eos < dimensions["vocab_size"]:
        raise ValueError("eos_token_id must be a vocabulary id")
    return HybridConfig(tuple(layer_types), **dimensions, **scales, eos_token_id=eos)


def load_config(model_dir: Path) -> HybridConfig:
    return parse_config(read_object(model_dir / "config.json"))
