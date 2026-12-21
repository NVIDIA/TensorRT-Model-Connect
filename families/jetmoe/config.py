# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint metadata and tensor layouts for JetMoE."""

import json
from dataclasses import dataclass
from pathlib import Path


PREFILL_CHUNK = 64
MAX_CAPACITY = 4096
BFLOAT16_MAX = 3.3895313892515355e38


@dataclass(frozen=True)
class Config:
    d_model: int
    ffn_hidden_size: int
    kv_n_heads: int
    head_dim: int
    n_layers: int
    vocab_size: int
    capacity: int
    moe_num_experts: int
    moe_top_k: int
    rope_theta: float
    rms_norm_eps: float
    bos_token_id: int
    eos_token_id: int
    precision: str = "bf16"

    @property
    def kv_width(self) -> int:
        return self.kv_n_heads * self.head_dim

    @property
    def n_heads(self) -> int:
        return self.kv_n_heads * self.moe_top_k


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
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _integer(value: object, label: str, lo: int, hi: int) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{label} must be an integer in [{lo}, {hi}]")
    return value


def _dimension(raw: dict, name: str, maximum: int, alias: str | None = None) -> int:
    fields = [key for key in (name, alias) if key is not None and key in raw]
    if not fields:
        raise ValueError(f"JetMoE config is missing {name}")
    values = [_integer(raw[key], key, 1, maximum) for key in fields]
    if len(set(values)) != 1:
        raise ValueError(f"JetMoE {name} and {alias} disagree")
    return values[0]


def _positive_float(value: object, label: str, minimum: float, maximum: float) -> float:
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"JetMoE {label} must be in [{minimum}, {maximum}]")
    return float(value)


def read_config(raw: dict, requested_capacity: int | None) -> Config:
    architectures = raw.get("architectures")
    if raw.get("model_type") != "jetmoe" or architectures not in (
        ["JetMoEForCausalLM"],
        ["JetMoeForCausalLM"],
    ):
        raise ValueError("Expected a JetMoeForCausalLM checkpoint")
    if (
        raw.get("quantization_config") is not None
        or raw.get("tie_word_embeddings", True) is not True
        or raw.get("glu", True) is not True
        or raw.get("activation_function", "silu") != "silu"
        or raw.get("rotary_percent", 1.0) != 1.0
        or raw.get("rope_scaling") is not None
        or raw.get("rope_parameters") is not None
    ):
        raise ValueError("JetMoE requires unquantized tied weights, SwiGLU and full default RoPE")
    width = _dimension(raw, "hidden_size", 32768)
    kv_heads = _dimension(raw, "num_key_value_heads", 64)
    head_dim = _dimension(raw, "kv_channels", 256)
    experts = _dimension(raw, "num_local_experts", 64, "moe_num_experts")
    top_k = _dimension(raw, "num_experts_per_tok", experts, "moe_top_k")
    if head_dim % 2:
        raise ValueError("JetMoE kv_channels must be even")
    heads = _integer(
        raw.get("num_attention_heads", kv_heads * top_k), "num_attention_heads", 1, 256
    )
    if heads != kv_heads * top_k:
        raise ValueError("JetMoE query heads must equal KV heads times the attention top-k")
    vocab = _dimension(raw, "vocab_size", 262144)
    maximum = min(
        _dimension(raw, "max_position_embeddings", (1 << 31) - 1, "n_positions"), MAX_CAPACITY
    )
    capacity = _integer(
        maximum if requested_capacity is None else requested_capacity,
        "max_sequence_length",
        2,
        maximum,
    )
    theta = _positive_float(raw.get("rope_theta", 10000.0), "rope_theta", 1.0, 2.0**32)
    epsilon = _positive_float(raw.get("rms_norm_eps", 1e-6), "rms_norm_eps", 2.0**-126, 1.0)
    if "layer_norm_epsilon" in raw and raw["layer_norm_epsilon"] != epsilon:
        raise ValueError("JetMoE normalization epsilon aliases disagree")
    return Config(
        d_model=width,
        ffn_hidden_size=_dimension(raw, "intermediate_size", 32768, "ffn_hidden_size"),
        kv_n_heads=kv_heads,
        head_dim=head_dim,
        n_layers=_dimension(raw, "num_hidden_layers", 128, "num_layers"),
        vocab_size=vocab,
        capacity=capacity,
        moe_num_experts=experts,
        moe_top_k=top_k,
        rope_theta=theta,
        rms_norm_eps=epsilon,
        bos_token_id=_integer(raw.get("bos_token_id"), "bos_token_id", 0, vocab - 1),
        eos_token_id=_integer(raw.get("eos_token_id"), "eos_token_id", 0, vocab - 1),
    )


def tensor_shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    width, experts = cfg.d_model, cfg.moe_num_experts
    shapes = {
        "model.embed_tokens.weight": (cfg.vocab_size, width),
        "model.norm.weight": (width,),
    }
    layer_shapes = {
        "input_layernorm.weight": (width,),
        "post_attention_layernorm.weight": (width,),
        "self_attention.kv_proj.weight": (2 * cfg.kv_width, width),
        "self_attention.experts.input_linear.weight": (experts, cfg.kv_width, width),
        "self_attention.experts.output_linear.weight": (experts, width, cfg.kv_width),
        "self_attention.experts.router.layer.weight": (experts, width),
        "self_attention.experts.bias": (width,),
        "mlp.input_linear.weight": (experts, 2 * cfg.ffn_hidden_size, width),
        "mlp.output_linear.weight": (experts, width, cfg.ffn_hidden_size),
        "mlp.router.layer.weight": (experts, width),
        "mlp.bias": (width,),
    }
    for layer in range(cfg.n_layers):
        shapes.update({f"model.layers.{layer}.{key}": shape for key, shape in layer_shapes.items()})
    return shapes
