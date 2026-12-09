# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arcee decoder topology and its checkpoint tensor contract."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


MAX_CAPACITY = 65536
PREFILL_CHUNK = 64
INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class Yarn:
    factor: float
    original_context: int
    beta_fast: float
    beta_slow: float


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
    rope: Yarn | None = None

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
    if raw.get("model_type") != "arcee" or raw.get("architectures") != ["ArceeForCausalLM"]:
        raise ValueError("Expected a ArceeForCausalLM checkpoint")
    for field, required in (
        ("attention_bias", False),
        ("mlp_bias", False),
        ("tie_word_embeddings", False),
        ("hidden_act", "relu2"),
    ):
        value = raw.get(field, required)
        if type(value) is not type(required) or value != required:
            raise ValueError(f"Arcee requires {field}={required!r}")
    if "quantization_config" in raw:
        raise ValueError("Arcee requires an unquantized BF16 checkpoint")

    width = _integer(raw.get("hidden_size", 2560), "hidden_size", 1, 32768)
    intermediate = _integer(raw.get("intermediate_size", 18432), "intermediate_size", 1, 131072)
    heads = _integer(raw.get("num_attention_heads", 32), "num_attention_heads", 1, 256)
    kv_heads = _integer(raw.get("num_key_value_heads", heads), "num_key_value_heads", 1, heads)
    dim = _integer(raw.get("head_dim", width // heads), "head_dim", 2, 256)
    if heads % kv_heads or dim % 2:
        raise ValueError("Arcee requires whole GQA groups and an even head_dim")
    layers = _integer(raw.get("num_hidden_layers", 32), "num_hidden_layers", 1, 128)
    vocab = _integer(raw.get("vocab_size", 32000), "vocab_size", 1, 262144)
    positional = _integer(
        raw.get("max_position_embeddings", 4096), "max_position_embeddings", 2, INT32_MAX
    )
    maximum = min(MAX_CAPACITY, positional)
    capacity = (
        maximum
        if requested_capacity is None
        else _integer(requested_capacity, "max_sequence_length", 2, maximum)
    )
    bos = _integer(raw.get("bos_token_id", 128000), "bos_token_id", 0, vocab - 1)
    eos = _integer(raw.get("eos_token_id", 128001), "eos_token_id", 0, vocab - 1)
    eps = _float(raw.get("rms_norm_eps", 1e-5), "rms_norm_eps", 2.0**-126, 1.0)
    rope, theta = _read_rope(raw, positional)
    return Config(
        width,
        intermediate,
        heads,
        kv_heads,
        dim,
        layers,
        vocab,
        capacity,
        bos,
        eos,
        eps,
        theta,
        rope,
    )


def _read_rope(raw: dict, positional: int) -> tuple[Yarn | None, float]:
    if raw.get("rope_scaling") is not None and raw.get("rope_parameters") is not None:
        raise ValueError("Arcee cannot use both rope_scaling and rope_parameters")
    theta = raw.get("rope_theta", 10000.0)
    field = "rope_parameters" if raw.get("rope_parameters") is not None else "rope_scaling"
    if raw.get(field) is None:
        return None, _float(theta, "rope_theta", 1.01, 2.0**32)
    values = raw[field]
    if not isinstance(values, dict):
        raise ValueError(f"{field} must be an object")
    theta = _float(values.get("rope_theta", theta), "rope_theta", 1.01, 2.0**32)
    mode = values.get("rope_type", values.get("type", "default"))
    if values.get("type", mode) != mode:
        raise ValueError("Arcee RoPE type fields disagree")
    basic = {"type", "rope_type", "rope_theta"}
    if mode == "default" and not values.keys() - basic:
        return None, theta
    yarn = {"factor", "original_max_position_embeddings", "beta_fast", "beta_slow", "mscale"}
    if mode != "yarn" or values.keys() - (basic | yarn):
        raise ValueError("Arcee requires default RoPE or full-width YaRN")
    if "mscale" in values:
        _float(values["mscale"], "mscale", 1.0, 1.0)
    original = _integer(
        values.get("original_max_position_embeddings", positional),
        "original_max_position_embeddings",
        2,
        positional,
    )
    if "factor" not in values:
        raise ValueError("Arcee YaRN requires the factor field")
    factor = _float(
        positional / original if values["factor"] is None else values["factor"],
        "factor",
        1.0,
        256.0,
    )
    fast = _float(values.get("beta_fast", 32.0), "beta_fast", 1.0, 256.0)
    slow = _float(values.get("beta_slow", 1.0), "beta_slow", 1.0, fast)
    return Yarn(factor, original, fast, slow), theta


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
        "mlp.up_proj.weight": (cfg.intermediate, cfg.width),
        "mlp.down_proj.weight": (cfg.width, cfg.intermediate),
    }
    for layer in range(cfg.layers):
        shapes.update({f"model.layers.{layer}.{key}": shape for key, shape in layer_shapes.items()})
    return shapes
