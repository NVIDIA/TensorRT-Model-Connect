# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helium decoder topology and its checkpoint tensor contract."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


PREFILL_CHUNK = 64
MAX_CAPACITY = 4096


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
    bos: int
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


def parse_json(payload: str | bytes, name: str) -> dict:
    value = json.loads(payload, object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain an object")
    return value


def read_json(path: Path) -> dict:
    return parse_json(path.read_bytes(), path.name)


def _integer(value: object, label: str, lo: int, hi: int) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{label} must be an integer in [{lo}, {hi}]")
    return value


def _float(value: object, label: str, lo: float, hi: float) -> float:
    if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
        raise ValueError(f"{label} must be finite and in [{lo}, {hi}]")
    return float(value)


def read_config(raw: dict, requested_capacity: int | None) -> Config:
    if raw.get("model_type") != "helium" or raw.get("architectures") != ["HeliumForCausalLM"]:
        raise ValueError("Expected a HeliumForCausalLM checkpoint")
    for field, required in (
        ("attention_bias", False),
        ("mlp_bias", False),
        ("tie_word_embeddings", False),
        ("hidden_act", "silu"),
        ("pretraining_tp", 1),
    ):
        value = raw.get(field, required)
        if type(value) is not type(required) or value != required:
            raise ValueError(f"Helium requires {field}={required!r}")
    if any(raw.get(field) is not None for field in ("rope_scaling", "quantization_config")):
        raise ValueError("Helium requires default RoPE and unquantized weights")
    width = _integer(raw.get("hidden_size", 2560), "hidden_size", 2, 4096)
    intermediate = _integer(raw.get("intermediate_size", 7040), "intermediate_size", 1, 16384)
    heads = _integer(raw.get("num_attention_heads", 20), "num_attention_heads", 1, 32)
    kv_heads = _integer(raw.get("num_key_value_heads", 20), "num_key_value_heads", 1, 32)
    dim = _integer(raw.get("head_dim", 128), "head_dim", 2, 256)
    if heads != kv_heads or width != heads * dim or dim % 2:
        raise ValueError("Helium requires full multi-head attention with an even head width")
    layers = _integer(raw.get("num_hidden_layers", 24), "num_hidden_layers", 1, 32)
    vocab = _integer(raw.get("vocab_size", 48000), "vocab_size", 4, 48000)
    maximum = _integer(
        raw.get("max_position_embeddings", 4096), "max_position_embeddings", 2, MAX_CAPACITY
    )
    capacity = (
        maximum
        if requested_capacity is None
        else _integer(requested_capacity, "max_sequence_length", 2, maximum)
    )
    bos = _integer(raw.get("bos_token_id", 1), "bos_token_id", 1, 1)
    eos = _integer(raw.get("eos_token_id", 2), "eos_token_id", 2, 2)
    _integer(raw.get("pad_token_id", 3), "pad_token_id", 3, 3)
    eps = _float(raw.get("rms_norm_eps", 1e-8), "rms_norm_eps", 2.0**-126, 1.0)
    rope = raw.get("rope_parameters")
    theta = raw.get("rope_theta", 100000.0)
    if rope is not None:
        if (
            not isinstance(rope, dict)
            or rope.keys() - {"rope_type", "rope_theta"}
            or rope.get("rope_type", "default") != "default"
        ):
            raise ValueError("Helium requires full-width default rotary embeddings")
        theta = rope.get("rope_theta", theta)
    theta = _float(theta, "rope_theta", 1.01, 2.0**32)
    return Config(
        width, intermediate, heads, kv_heads, dim, layers, vocab, capacity, bos, eos, eps, theta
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
        "self_attn.k_proj.weight": (cfg.kv_width, cfg.width),
        "self_attn.v_proj.weight": (cfg.kv_width, cfg.width),
        "self_attn.o_proj.weight": (cfg.width, cfg.query_width),
        "mlp.gate_proj.weight": (cfg.intermediate, cfg.width),
        "mlp.up_proj.weight": (cfg.intermediate, cfg.width),
        "mlp.down_proj.weight": (cfg.width, cfg.intermediate),
    }
    for layer in range(cfg.layers):
        shapes.update({f"model.layers.{layer}.{key}": shape for key, shape in layer_shapes.items()})
    return shapes
