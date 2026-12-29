# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry for the Dory2.0 looped hybrid decoder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"
MLP = "mlp"
VALID_LAYER_TYPES = (LINEAR_ATTENTION, FULL_ATTENTION, MLP)


def read_json(path: Path) -> dict:
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"{path.name} repeats key {key!r}")
            result[key] = value
        return result

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return data


def _int(data: dict, name: str, low: int = 1, high: int = 2**31 - 1) -> int:
    value = data.get(name)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Dory2 {name} must be an integer in [{low}, {high}]")
    return value


def _bool(data: dict, name: str) -> bool:
    value = data.get(name)
    if type(value) is not bool:
        raise ValueError(f"Dory2 {name} must be boolean")
    return value


@dataclass(frozen=True)
class Dory2Config:
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float
    eos_token_id: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    linear_num_householder: int
    n_input_layers: int
    n_recurrent_layers: int
    n_output_layers: int
    n_recurrent_loops: int
    loop_conditioning_hidden_size: int
    loop_conditioning_max_loops: int
    loop_adapter_rank: int
    loop_input_mixing: bool

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layer_types)

    @property
    def q_width(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def key_width(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def value_width(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def norm_group(self) -> int:
        return self.value_width // self.linear_num_key_heads

    @property
    def conv_width(self) -> int:
        m = self.linear_num_householder
        return m * self.value_width + (m + 1) * self.key_width

    @property
    def recurrent_shape(self) -> tuple[int, int, int]:
        return (self.linear_num_value_heads, self.linear_key_head_dim, self.linear_value_head_dim)

    @property
    def input_layer_range(self) -> range:
        return range(0, self.n_input_layers)

    @property
    def recurrent_layer_range(self) -> range:
        return range(self.n_input_layers, self.n_input_layers + self.n_recurrent_layers)

    @property
    def output_layer_range(self) -> range:
        start = self.n_input_layers + self.n_recurrent_layers
        return range(start, start + self.n_output_layers)

    @classmethod
    def from_dict(cls, data: dict) -> Dory2Config:
        if data.get("model_type") != "dory2" or data.get("architectures") != ["Dory2ForCausalLM"]:
            raise ValueError("Expected Dory2ForCausalLM checkpoint metadata")
        if data.get("tie_word_embeddings") is not False:
            raise ValueError("Dory2 requires untied embeddings (tie_word_embeddings=false)")
        if data.get("hidden_act") != "relu2":
            raise ValueError("Dory2 requires squared-ReLU activation (hidden_act='relu2')")
        if data.get("attention_bias", False) is not False or data.get("mlp_bias", False) is not False:
            raise ValueError("Dory2 does not support attention_bias or mlp_bias")
        if data.get("loop_conditioning", True) is not True or data.get("loop_seam", True) is not True:
            raise ValueError("Dory2 requires loop_conditioning=true and loop_seam=true")
        kv_mode = data.get("recurrent_kv_cache_mode", "per_loop")
        if kv_mode != "per_loop":
            raise ValueError(f"Dory2 only supports recurrent_kv_cache_mode='per_loop', got {kv_mode!r}")

        hidden = _int(data, "hidden_size", high=16384)
        intermediate = _int(data, "intermediate_size", high=65536)
        vocab = _int(data, "vocab_size", low=256, high=262144)
        max_pos = _int(data, "max_position_embeddings", low=2, high=1048576)

        num_heads = _int(data, "num_attention_heads", high=256)
        kv_heads = _int(data, "num_key_value_heads", high=num_heads)
        if num_heads % kv_heads != 0:
            raise ValueError("Dory2 num_attention_heads must be divisible by num_key_value_heads")
        head_dim = _int(data, "head_dim", high=512) if "head_dim" in data else hidden // num_heads
        if head_dim <= 0:
            raise ValueError("Dory2 head_dim must be positive")

        lin_key_heads = _int(data, "linear_num_key_heads", high=128)
        lin_val_heads = _int(data, "linear_num_value_heads", high=256)
        if lin_val_heads % lin_key_heads != 0:
            raise ValueError("Dory2 linear_num_value_heads must be divisible by linear_num_key_heads")
        lin_key_dim = _int(data, "linear_key_head_dim", high=256)
        lin_val_dim = _int(data, "linear_value_head_dim", high=256)
        kernel_size = _int(data, "linear_conv_kernel_dim", low=2, high=8)
        householder = _int(data, "linear_num_householder", low=1, high=8)

        num_layers = _int(data, "num_hidden_layers", low=3, high=256)
        n_input = _int(data, "n_input_layers", low=1, high=num_layers)
        n_recurrent = _int(data, "n_recurrent_layers", low=1, high=num_layers)
        n_output = _int(data, "n_output_layers", low=1, high=num_layers)
        if n_input + n_recurrent + n_output != num_layers:
            raise ValueError("Dory2 n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers")

        layers = data.get("layer_types")
        if (
            not isinstance(layers, list)
            or len(layers) != num_layers
            or any(kind not in VALID_LAYER_TYPES for kind in layers)
        ):
            raise ValueError("Dory2 layer_types must list linear_attention, full_attention, or mlp for every layer")

        n_loops = _int(data, "n_recurrent_loops", low=1, high=16)
        cond_dim = _int(data, "loop_conditioning_hidden_size", low=2, high=4096)
        if cond_dim % 2 != 0:
            raise ValueError("Dory2 loop_conditioning_hidden_size must be even")
        cond_max_loops = _int(data, "loop_conditioning_max_loops", low=1, high=16)
        adapter_rank = _int(data, "loop_adapter_rank", low=0, high=4096)
        input_mixing = _bool(data, "loop_input_mixing")

        eps = data.get("rms_norm_eps")
        if type(eps) not in (float, int) or not np.finfo(np.float32).tiny <= eps <= 1.0:
            raise ValueError("Dory2 rms_norm_eps must be a positive finite float32 epsilon")

        eos = _int(data, "eos_token_id", low=0, high=vocab - 1)

        return cls(
            hidden_size=hidden,
            intermediate_size=intermediate,
            vocab_size=vocab,
            max_position_embeddings=max_pos,
            layer_types=tuple(layers),
            rms_norm_eps=float(eps),
            eos_token_id=eos,
            num_attention_heads=num_heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            linear_num_key_heads=lin_key_heads,
            linear_num_value_heads=lin_val_heads,
            linear_key_head_dim=lin_key_dim,
            linear_value_head_dim=lin_val_dim,
            linear_conv_kernel_dim=kernel_size,
            linear_num_householder=householder,
            n_input_layers=n_input,
            n_recurrent_layers=n_recurrent,
            n_output_layers=n_output,
            n_recurrent_loops=n_loops,
            loop_conditioning_hidden_size=cond_dim,
            loop_conditioning_max_loops=cond_max_loops,
            loop_adapter_rank=adapter_rank,
            loop_input_mixing=input_mixing,
        )


def read_eos_token_ids(model_dir: Path, cfg: Dory2Config) -> tuple[int, ...]:
    """Read EOS token IDs from generation_config.json when present, else config.json."""
    gen_path = model_dir / "generation_config.json"
    if not gen_path.is_file():
        return (cfg.eos_token_id,)
    gen_data = read_json(gen_path)
    raw = gen_data.get("eos_token_id")
    if raw is None:
        return (cfg.eos_token_id,)
    ids = [raw] if type(raw) is int else raw
    if not isinstance(ids, list) or not ids or any(type(x) is not int or not 0 <= x < cfg.vocab_size for x in ids):
        raise ValueError("Dory2 generation_config.json has invalid eos_token_id")
    deduped: list[int] = []
    for token_id in ids:
        if token_id not in deduped:
            deduped.append(token_id)
    if cfg.eos_token_id not in deduped:
        deduped.append(cfg.eos_token_id)
    return tuple(deduped)
