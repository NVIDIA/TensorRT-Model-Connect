# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zamba v1 topology and safetensors layout."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    width: int
    intermediate: int
    heads: int
    block_types: tuple[str, ...]
    mamba_expand: int
    mamba_heads: int
    d_state: int
    d_conv: int
    dt_rank: int
    vocab: int
    capacity: int
    bos: int
    eos: int
    epsilon: float

    @property
    def head_dim(self) -> int:
        return 2 * self.width // self.heads

    @property
    def conv_dim(self) -> int:
        return self.mamba_expand * self.width

    @property
    def mamba_head_dim(self) -> int:
        return self.conv_dim // self.mamba_heads

    @property
    def hybrid_layer_ids(self) -> tuple[int, ...]:
        return tuple(index for index, kind in enumerate(self.block_types) if kind == "hybrid")


def _unique_object(items: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Repeated JSON key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain an object")
    return result


def _integer(value: object, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def read_config(raw: dict, requested_capacity: int | None) -> Config:
    if raw.get("model_type") != "zamba" or raw.get("architectures") != ["ZambaForCausalLM"]:
        raise ValueError("Expected a ZambaForCausalLM checkpoint")
    for name, expected in (
        ("hidden_act", "gelu"),
        ("hidden_mamba_act", "silu"),
        ("mamba_conv_bias", True),
        ("mamba_proj_bias", False),
        ("tie_word_embeddings", True),
        ("quantization_config", None),
        ("sliding_window", None),
    ):
        value = raw.get(name, expected)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Zamba requires {name}={expected!r}")

    width = _integer(raw.get("hidden_size"), "hidden_size", 2, 8192)
    intermediate = _integer(raw.get("intermediate_size"), "intermediate_size", 1, 32768)
    heads = _integer(raw.get("num_attention_heads"), "num_attention_heads", 1, 128)
    kv_heads = _integer(raw.get("num_key_value_heads", heads), "num_key_value_heads", 1, heads)
    if kv_heads != heads or 2 * width % heads or not 2 <= 2 * width // heads <= 512:
        raise ValueError("Zamba requires equal query/KV heads and attention head size in [2, 512]")

    layers = _integer(raw.get("num_hidden_layers"), "num_hidden_layers", 1, 128)
    block_types = raw.get("layers_block_type")
    if (
        not isinstance(block_types, list)
        or len(block_types) != layers
        or any(kind not in ("mamba", "hybrid") for kind in block_types)
        or "hybrid" not in block_types
    ):
        raise ValueError("Invalid Zamba layers_block_type")
    expand = _integer(raw.get("mamba_expand"), "mamba_expand", 1, 8)
    mamba_heads = _integer(raw.get("n_mamba_heads"), "n_mamba_heads", 1, 128)
    if width * expand % mamba_heads:
        raise ValueError("Zamba Mamba projection width must be divisible by n_mamba_heads")
    state = _integer(raw.get("mamba_d_state"), "mamba_d_state", 1, 256)
    conv = _integer(raw.get("mamba_d_conv"), "mamba_d_conv", 2, 16)
    rank = _integer(raw.get("mamba_dt_rank"), "mamba_dt_rank", 1, 1024)
    max_context = min(
        _integer(raw.get("max_position_embeddings"), "max_position_embeddings", 2, 2**31 - 1), 4096
    )
    capacity = (
        max_context
        if requested_capacity is None
        else _integer(requested_capacity, "max_sequence_length", 2, max_context)
    )
    vocab = _integer(raw.get("vocab_size"), "vocab_size", 3, 262144)
    bos = _integer(raw.get("bos_token_id"), "bos_token_id", 0, vocab - 1)
    eos = _integer(raw.get("eos_token_id"), "eos_token_id", 0, vocab - 1)
    epsilon = raw.get("rms_norm_eps", 1e-5)
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or not 1e-12 <= epsilon <= 1:
        raise ValueError("Invalid Zamba rms_norm_eps")
    return Config(
        width,
        intermediate,
        heads,
        tuple(block_types),
        expand,
        mamba_heads,
        state,
        conv,
        rank,
        vocab,
        capacity,
        bos,
        eos,
        float(epsilon),
    )


def tensor_shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    width, inner = cfg.width, cfg.conv_dim
    heads, channel, state_size = cfg.mamba_heads, cfg.mamba_head_dim, cfg.d_state
    shapes = {
        "model.embed_tokens.weight": (cfg.vocab, width),
        "model.final_layernorm.weight": (width,),
    }
    shared = {
        "input_layernorm.weight": (2 * width,),
        "pre_ff_layernorm.weight": (width,),
        "self_attn.q_proj.weight": (2 * width, 2 * width),
        "self_attn.k_proj.weight": (2 * width, 2 * width),
        "self_attn.v_proj.weight": (2 * width, 2 * width),
        "self_attn.o_proj.weight": (width, 2 * width),
        "feed_forward.gate_proj.weight": (cfg.intermediate, width),
        "feed_forward.up_proj.weight": (cfg.intermediate, width),
        "feed_forward.down_proj.weight": (width, cfg.intermediate),
    }
    mamba = {
        "input_layernorm.weight": (width,),
        "mamba.in_proj.weight": (2 * inner, width),
        "mamba.conv1d.weight": (inner, 1, cfg.d_conv),
        "mamba.conv1d.bias": (inner,),
        "mamba.x_proj_weight": (heads, cfg.dt_rank + 2 * state_size, channel),
        "mamba.dt_proj_weight": (heads, channel, cfg.dt_rank),
        "mamba.dt_proj_bias": (heads, channel),
        "mamba.A_log": (heads, channel, state_size),
        "mamba.D": (heads, channel),
        "mamba.out_proj.weight": (width, inner),
    }
    shared_owner = cfg.hybrid_layer_ids[0]
    for index, kind in enumerate(cfg.block_types):
        prefix = f"model.layers.{index}."
        if kind == "hybrid":
            shapes[prefix + "linear.weight"] = (width, width)
            if index == shared_owner:
                shapes.update(
                    {prefix + "shared_transf." + name: shape for name, shape in shared.items()}
                )
            prefix += "mamba_decoder."
        shapes.update({prefix + name: shape for name, shape in mamba.items()})
    return shapes
