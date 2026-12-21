# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nanbeige looped decoder topology and its checkpoint tensor contract."""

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
    num_loops: int
    skip_loop_final_norm: bool
    vocab: int
    capacity: int
    bos: int
    eos: int
    epsilon: float
    theta: float
    tie_word_embeddings: bool

    @property
    def query_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def kv_layers(self) -> int:
        return self.layers * self.num_loops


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


def _boolean(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{label} must be a boolean")
    return value


def _float(value: object, label: str, lo: float, hi: float) -> float:
    if type(value) is int:
        if not lo <= value <= hi:
            raise ValueError(f"{label} must be finite and in [{lo}, {hi}]")
        return float(value)
    if type(value) is not float or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{label} must be finite and in [{lo}, {hi}]")
    return value


def _parse_rope_theta(raw: dict) -> float:
    theta = _float(raw.get("rope_theta", 10000.0), "rope_theta", 1.0, 2.0**32)
    if raw.get("rope_scaling") is not None:
        raise ValueError("Nanbeige does not support rope_scaling")
    if raw.get("rope_parameters") is not None:
        raise ValueError("Nanbeige does not support rope_parameters")
    return theta


def _parse_num_loops(raw: dict) -> int:
    raw_num_loops = _integer(raw.get("num_loops", 1), "num_loops", 1, 16)
    loop_weights = raw.get("loop_loss_weights")
    if loop_weights is None:
        return raw_num_loops
    if not isinstance(loop_weights, list) or any(
        (type(w) is not int and (type(w) is not float or not math.isfinite(w)))
        for w in loop_weights
    ):
        raise ValueError("Nanbeige loop_loss_weights must be a list of finite numbers")
    if not loop_weights:
        return raw_num_loops
    effective = len(loop_weights) + 1
    if not 1 <= effective <= 16:
        raise ValueError("Nanbeige effective loop count must be in [1, 16]")
    return effective


def read_config(raw: dict, requested_capacity: int | None) -> Config:
    if raw.get("model_type") != "nanbeige" or raw.get("architectures") != ["NanbeigeForCausalLM"]:
        raise ValueError("Expected a NanbeigeForCausalLM checkpoint")
    if "quantization_config" in raw and raw["quantization_config"] is not None:
        raise ValueError("Nanbeige requires an unquantized BF16 checkpoint")

    hidden_act = raw.get("hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(f"Nanbeige supports only hidden_act='silu', got {hidden_act!r}")

    if _boolean(raw.get("attention_bias", False), "attention_bias"):
        raise ValueError("Nanbeige requires attention_bias=False")
    if _integer(raw.get("pretraining_tp", 1), "pretraining_tp", 1, 1) != 1:
        raise ValueError("Nanbeige requires pretraining_tp=1")

    tie_word_embeddings = _boolean(raw.get("tie_word_embeddings", False), "tie_word_embeddings")
    skip_loop_final_norm = _boolean(raw.get("skip_loop_final_norm", False), "skip_loop_final_norm")

    width = _integer(raw.get("hidden_size", 4096), "hidden_size", 2, 32768)
    intermediate = _integer(raw.get("intermediate_size", 11008), "intermediate_size", 1, 131072)
    heads = _integer(raw.get("num_attention_heads", 32), "num_attention_heads", 1, 256)
    raw_kv_heads = raw.get("num_key_value_heads")
    kv_heads = (
        heads if raw_kv_heads is None else _integer(raw_kv_heads, "num_key_value_heads", 1, heads)
    )
    if heads % kv_heads != 0:
        raise ValueError("Nanbeige num_attention_heads must be divisible by num_key_value_heads")

    raw_head_dim = raw.get("head_dim")
    if raw_head_dim is None:
        if width % heads != 0:
            raise ValueError("Nanbeige hidden_size must be divisible by num_attention_heads")
        head_dim = width // heads
    else:
        head_dim = _integer(raw_head_dim, "head_dim", 2, 512)
    if not 2 <= head_dim <= 512 or head_dim % 2 != 0:
        raise ValueError("Nanbeige head_dim must be an even integer in [2, 512]")

    layers = _integer(raw.get("num_hidden_layers", 32), "num_hidden_layers", 1, 128)
    num_loops = _parse_num_loops(raw)
    if layers * num_loops > 256:
        raise ValueError(
            "Nanbeige logical KV layer count (num_hidden_layers * num_loops) exceeds 256"
        )

    vocab = _integer(raw.get("vocab_size", 32000), "vocab_size", 1, 262144)
    positional = _integer(
        raw.get("max_position_embeddings", 2048), "max_position_embeddings", 2, INT32_MAX
    )
    maximum = min(MAX_CAPACITY, positional)
    capacity = (
        maximum
        if requested_capacity is None
        else _integer(requested_capacity, "max_sequence_length", 2, maximum)
    )

    bos = _integer(raw.get("bos_token_id", 1), "bos_token_id", 0, vocab - 1)
    eos = _integer(raw.get("eos_token_id", 2), "eos_token_id", 0, vocab - 1)
    eps = _float(raw.get("rms_norm_eps", 1e-6), "rms_norm_eps", 2.0**-126, 1.0)
    theta = _parse_rope_theta(raw)

    return Config(
        width=width,
        intermediate=intermediate,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        layers=layers,
        num_loops=num_loops,
        skip_loop_final_norm=skip_loop_final_norm,
        vocab=vocab,
        capacity=capacity,
        bos=bos,
        eos=eos,
        epsilon=eps,
        theta=theta,
        tie_word_embeddings=tie_word_embeddings,
    )


def tensor_shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (cfg.vocab, cfg.width),
        "model.norm.weight": (cfg.width,),
    }
    if not cfg.tie_word_embeddings:
        shapes["lm_head.weight"] = (cfg.vocab, cfg.width)

    for layer_idx in range(cfg.layers):
        prefix = f"model.layers.{layer_idx}."
        shapes[prefix + "input_layernorm.weight"] = (cfg.width,)
        shapes[prefix + "self_attn.q_proj.weight"] = (cfg.query_width, cfg.width)
        shapes[prefix + "self_attn.k_proj.weight"] = (cfg.kv_width, cfg.width)
        shapes[prefix + "self_attn.v_proj.weight"] = (cfg.kv_width, cfg.width)
        shapes[prefix + "self_attn.o_proj.weight"] = (cfg.width, cfg.query_width)
        shapes[prefix + "post_attention_layernorm.weight"] = (cfg.width,)
        shapes[prefix + "mlp.gate_proj.weight"] = (cfg.intermediate, cfg.width)
        shapes[prefix + "mlp.up_proj.weight"] = (cfg.intermediate, cfg.width)
        shapes[prefix + "mlp.down_proj.weight"] = (cfg.width, cfg.intermediate)

    return shapes
