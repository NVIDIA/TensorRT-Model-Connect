# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference configuration for the sigmoid-routed AFMoE decoder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .support import matches_identity

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"
MAX_CONTEXT_LENGTH = 131072


def _integer(config: dict, name: str, default: int, minimum: int, maximum: int) -> int:
    value = config.get(name, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _positive_f32(config: dict, name: str, default: float) -> float:
    value = config.get(name, default)
    if type(value) not in (int, float) or not 2**-126 <= value <= 3.4028234663852886e38:
        raise ValueError(f"{name} must be positive and normal in FP32")
    return float(value)


def _boolean(config: dict, name: str, default: bool) -> bool:
    value = config.get(name, default)
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def read_json(path: Path) -> dict:
    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        result: dict = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path.name} has duplicate key {key!r}")
            result[key] = value
        return result

    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return result


def _rope_theta(config: dict) -> float:
    parameters = config.get("rope_parameters")
    if parameters is not None:
        if (
            not isinstance(parameters, dict)
            or parameters.get("rope_type", "default") != "default"
            or parameters.keys() - {"rope_type", "rope_theta"}
        ):
            raise ValueError("rope_parameters must specify unscaled default RoPE")
        config = {"rope_theta": parameters.get("rope_theta", config.get("rope_theta", 10000.0))}
    theta = _positive_f32(config, "rope_theta", 10000.0)
    if theta < 1.0:
        raise ValueError("rope_theta must be at least one")
    return theta


@dataclass(frozen=True)
class AfmoeConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_dense_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_experts: int
    num_experts_per_tok: int
    num_shared_experts: int
    max_position_embeddings: int
    sliding_window: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float
    rope_theta: float
    route_scale: float
    mup_enabled: bool

    @property
    def q_width(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def embedding_scale(self) -> float:
        return self.hidden_size**0.5 if self.mup_enabled else 1.0

    @classmethod
    def from_mapping(cls, config: dict) -> AfmoeConfig:
        if not matches_identity(config):
            raise ValueError("model_type and architectures must identify AfmoeForCausalLM")
        for name, expected in (
            ("hidden_act", "silu"),
            ("score_func", "sigmoid"),
            ("rope_scaling", None),
        ):
            if config.get(name, expected) != expected:
                raise ValueError(f"{name} must be {expected!r}")
        for name, expected in (("route_norm", True), ("tie_word_embeddings", False)):
            if _boolean(config, name, expected) != expected:
                raise ValueError(f"{name} must be {expected!r}")
        for name in ("num_expert_groups", "num_limited_groups", "n_group", "topk_group"):
            _integer(config, name, 1, 1, 1)

        layers = _integer(config, "num_hidden_layers", 32, 1, 128)
        heads = _integer(config, "num_attention_heads", 16, 1, 256)
        kv_heads = _integer(config, "num_key_value_heads", heads, 1, heads)
        if heads % kv_heads:
            raise ValueError("num_key_value_heads must divide num_attention_heads")
        head_dim = _integer(config, "head_dim", 128, 2, 256)
        if head_dim % 2:
            raise ValueError("head_dim must be even for rotate-half RoPE")

        frequency = _integer(config, "global_attn_every_n_layers", 4, 1, MAX_CONTEXT_LENGTH)
        layer_types = config.get(
            "layer_types",
            [SLIDING_ATTENTION if (i + 1) % frequency else FULL_ATTENTION for i in range(layers)],
        )
        if (
            not isinstance(layer_types, list)
            or len(layer_types) != layers
            or any(kind not in (FULL_ATTENTION, SLIDING_ATTENTION) for kind in layer_types)
        ):
            raise ValueError(
                "layer_types must list the local or global attention type of every layer"
            )

        experts = _integer(config, "num_experts", 64, 1, 256)
        return cls(
            vocab_size=_integer(config, "vocab_size", 200192, 1, 1 << 20),
            hidden_size=_integer(config, "hidden_size", 2048, 1, 16384),
            intermediate_size=_integer(config, "intermediate_size", 6144, 1, 65536),
            moe_intermediate_size=_integer(config, "moe_intermediate_size", 1408, 1, 16384),
            num_hidden_layers=layers,
            num_dense_layers=_integer(config, "num_dense_layers", 1, 0, layers),
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            num_experts=experts,
            num_experts_per_tok=_integer(config, "num_experts_per_tok", 6, 1, experts),
            num_shared_experts=_integer(config, "num_shared_experts", 2, 1, 4),
            max_position_embeddings=_integer(
                config, "max_position_embeddings", 16384, 1, MAX_CONTEXT_LENGTH
            ),
            sliding_window=_integer(config, "sliding_window", 1024, 1, MAX_CONTEXT_LENGTH),
            layer_types=tuple(layer_types),
            rms_norm_eps=_positive_f32(config, "rms_norm_eps", 1e-5),
            rope_theta=_rope_theta(config),
            route_scale=_positive_f32(config, "route_scale", 1.0),
            mup_enabled=_boolean(config, "mup_enabled", False),
        )


def load_config(model_dir: Path) -> AfmoeConfig:
    return AfmoeConfig.from_mapping(read_json(model_dir / "config.json"))
