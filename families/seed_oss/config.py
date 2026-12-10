# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seed-OSS decoder topology and its checkpoint tensor contract."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


MAX_CAPACITY = 4096
PREFILL_CHUNK = 64
INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class Config:
    width: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    vocab: int
    capacity: int
    eos: int
    epsilon: float
    theta: float

    @property
    def query_width(self):
        return self.heads * self.head_dim

    @property
    def kv_width(self):
        return self.kv_heads * self.head_dim


def unique_object(items: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Repeated JSON key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def _integer(value: object, label: str, lo: int, hi: int) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{label} must be an integer in [{lo}, {hi}]")
    return value


def _float(value: object, label: str, lo: float, hi: float) -> float:
    if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
        raise ValueError(f"{label} must be finite and in [{lo}, {hi}]")
    return float(value)


def read_config(raw: dict, requested_capacity: int | None) -> Config:
    if raw.get("model_type") != "seed_oss" or raw.get("architectures") != ["SeedOssForCausalLM"]:
        raise ValueError("Expected a SeedOssForCausalLM checkpoint")
    for field, required in (
        ("attention_bias", True),
        ("attention_out_bias", False),
        ("mlp_bias", False),
        ("tie_word_embeddings", False),
        ("hidden_act", "silu"),
    ):
        value = raw.get(field, required)
        if type(value) is not type(required) or value != required:
            raise ValueError(f"Seed-OSS requires {field}={required!r}")
    if "quantization_config" in raw:
        raise ValueError("Seed-OSS requires an unquantized BF16 checkpoint")

    width = _integer(raw.get("hidden_size", 4096), "hidden_size", 1, 32768)
    intermediate = _integer(raw.get("intermediate_size", 27648), "intermediate_size", 1, 131072)
    heads = _integer(raw.get("num_attention_heads", 80), "num_attention_heads", 1, 256)
    kv_heads = _integer(raw.get("num_key_value_heads", 8), "num_key_value_heads", 1, heads)
    dim = _integer(raw.get("head_dim", 128), "head_dim", 2, 256)
    if heads % kv_heads or dim % 2:
        raise ValueError("Seed-OSS requires whole GQA groups and an even head_dim")
    layers = _integer(raw.get("num_hidden_layers", 64), "num_hidden_layers", 1, 128)
    vocab = _integer(raw.get("vocab_size", 155136), "vocab_size", 1, 262144)
    positional = _integer(
        raw.get("max_position_embeddings", 524288), "max_position_embeddings", 2, INT32_MAX
    )
    maximum = min(MAX_CAPACITY, positional)
    capacity = (
        maximum
        if requested_capacity is None
        else _integer(requested_capacity, "max_sequence_length", 2, maximum)
    )
    eos = _integer(raw.get("eos_token_id", 2), "eos_token_id", 0, vocab - 1)
    eps = _float(raw.get("rms_norm_eps", 1e-6), "rms_norm_eps", 2.0**-126, 1.0)
    theta = raw.get("rope_theta", 10000.0)
    if "rope_scaling" in raw and "rope_parameters" in raw:
        raise ValueError("Seed-OSS cannot use both rope_scaling and rope_parameters")
    for field in ("rope_scaling", "rope_parameters"):
        if field not in raw:
            continue
        rope = raw[field]
        if (
            not isinstance(rope, dict)
            or rope.get("rope_type") != "default"
            or rope.keys() - {"rope_type", "rope_theta"}
        ):
            raise ValueError("Seed-OSS supports only default RoPE")
        theta = rope.get("rope_theta", theta)
    theta = _float(theta, "rope_theta", 1.0, 2.0**32)
    return Config(
        width, intermediate, heads, kv_heads, dim, layers, vocab, capacity, eos, eps, theta
    )


def tensor_shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    shapes = {
        "model.embed_tokens.weight": (cfg.vocab, cfg.width),
        "model.norm.weight": (cfg.width,),
        "lm_head.weight": (cfg.vocab, cfg.width),
    }
    layer_shapes = {
        "input_layernorm.weight": (cfg.width,),
        "post_attention_layernorm.weight": (cfg.width,),
        "self_attn.q_proj.weight": (cfg.query_width, cfg.width),
        "self_attn.q_proj.bias": (cfg.query_width,),
        "self_attn.k_proj.weight": (cfg.kv_width, cfg.width),
        "self_attn.k_proj.bias": (cfg.kv_width,),
        "self_attn.v_proj.weight": (cfg.kv_width, cfg.width),
        "self_attn.v_proj.bias": (cfg.kv_width,),
        "self_attn.o_proj.weight": (cfg.width, cfg.query_width),
        "mlp.gate_proj.weight": (cfg.intermediate, cfg.width),
        "mlp.up_proj.weight": (cfg.intermediate, cfg.width),
        "mlp.down_proj.weight": (cfg.width, cfg.intermediate),
    }
    for layer in range(cfg.layers):
        shapes.update({f"model.layers.{layer}.{key}": shape for key, shape in layer_shapes.items()})
    return shapes
