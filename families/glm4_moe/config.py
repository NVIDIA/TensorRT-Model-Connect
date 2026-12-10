# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture fields for the GLM-4 MoE causal decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .checkpoint_json import decode_object

_INT32_MAX = 2**31 - 1
_TRT_TOPK_MAX = 3840
_FP32_MIN_NORMAL = float.fromhex("0x1p-126")
_FP32_MAX = 3.4028235e38


@dataclass(frozen=True)
class Glm4MoeConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    first_k_dense_replace: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    rotary_dim: int
    attention_bias: bool
    use_qk_norm: bool
    tie_word_embeddings: bool
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    n_group: int
    topk_group: int
    norm_topk_prob: bool
    routed_scaling_factor: float
    num_nextn_predict_layers: int
    eos_token_ids: tuple[int, ...]

    @property
    def attention_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def shared_intermediate_size(self) -> int:
        return self.moe_intermediate_size * self.n_shared_experts


def _int_field(raw: dict, name: str, *, default: int | None = None, minimum: int = 1) -> int:
    if name not in raw:
        if default is None:
            raise ValueError(f"GLM-4 MoE config is missing {name}")
        return default
    value = raw[name]
    if type(value) is not int or not minimum <= value <= _INT32_MAX:
        raise ValueError(f"GLM-4 MoE {name} must be an integer in [{minimum}, {_INT32_MAX}]")
    return value


def _bool_field(raw: dict, name: str, *, default: bool) -> bool:
    if name not in raw:
        return default
    value = raw[name]
    if type(value) is not bool:
        raise ValueError(f"GLM-4 MoE {name} must be a boolean")
    return value


def _positive_number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not _FP32_MIN_NORMAL <= value <= _FP32_MAX:
        raise ValueError(f"GLM-4 MoE {name} must be finite, positive and normal in FP32")
    return float(value)


def _number_field(raw: dict, name: str, *, default: float) -> float:
    if name not in raw:
        return default
    return _positive_number(raw[name], name)


def _parse_eos_ids(value: object, vocab_size: int, source: str) -> tuple[int, ...]:
    items = [value] if type(value) is int else value
    if (
        not isinstance(items, list)
        or not items
        or len(items) > vocab_size
        or any(type(token) is not int or not 0 <= token < vocab_size for token in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError(
            f"GLM-4 MoE {source} eos_token_id must identify distinct vocabulary entries"
        )
    return tuple(items)


def _parse_rope(raw: dict, head_dim: int) -> tuple[float, int]:
    rope_params = raw.get("rope_parameters")
    rope_scaling = raw.get("rope_scaling")
    if rope_params is not None and not isinstance(rope_params, dict):
        raise ValueError("GLM-4 MoE rope_parameters must be an object or null")
    if rope_scaling is not None and not isinstance(rope_scaling, dict):
        raise ValueError("GLM-4 MoE rope_scaling must be an object or null")
    if rope_params is not None and rope_scaling is not None and rope_params != rope_scaling:
        raise ValueError("GLM-4 MoE rope_parameters and rope_scaling must not conflict")
    rope = rope_scaling if rope_scaling else (rope_params or {})
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type != "default":
        raise ValueError("GLM-4 MoE supports only default RoPE")
    if "rope_theta" in rope:
        theta = _positive_number(rope["rope_theta"], "rope_theta")
        if "rope_theta" in raw and _positive_number(raw["rope_theta"], "rope_theta") != theta:
            raise ValueError("GLM-4 MoE top-level and nested rope_theta must not conflict")
    else:
        theta = _number_field(raw, "rope_theta", default=10000.0)
    if "partial_rotary_factor" in rope:
        fraction = _positive_number(rope["partial_rotary_factor"], "partial_rotary_factor")
        if (
            "partial_rotary_factor" in raw
            and _positive_number(raw["partial_rotary_factor"], "partial_rotary_factor") != fraction
        ):
            raise ValueError(
                "GLM-4 MoE top-level and nested partial_rotary_factor must not conflict"
            )
    else:
        fraction = _number_field(raw, "partial_rotary_factor", default=0.5)
    dimensions = fraction * head_dim
    if (
        fraction > 1.0
        or not math.isfinite(dimensions)
        or dimensions != int(dimensions)
        or int(dimensions) <= 0
        or int(dimensions) % 2 != 0
    ):
        raise ValueError(
            "GLM-4 MoE rotary dimension must be a positive even integer within head_dim"
        )
    return theta, int(dimensions)


def load_config(model_dir: Path) -> Glm4MoeConfig:
    raw = decode_object((model_dir / "config.json").read_text(encoding="utf-8"))
    if raw.get("model_type") != "glm4_moe" or raw.get("architectures") != ["Glm4MoeForCausalLM"]:
        raise ValueError("GLM-4 MoE requires a Glm4MoeForCausalLM checkpoint")
    if raw.get("quantization_config") is not None:
        raise ValueError("GLM-4 MoE requires unquantized BF16 weights")
    hidden_act = raw.get("hidden_act", "silu") if "hidden_act" in raw else "silu"
    if hidden_act != "silu":
        raise ValueError("GLM-4 MoE requires hidden_act='silu'")

    vocab_size = _int_field(raw, "vocab_size", default=151552)
    hidden_size = _int_field(raw, "hidden_size", default=4096)
    intermediate_size = _int_field(raw, "intermediate_size", default=10944)
    moe_intermediate_size = _int_field(raw, "moe_intermediate_size", default=1408)
    num_hidden_layers = _int_field(raw, "num_hidden_layers", default=46)
    first_k_dense_replace = _int_field(raw, "first_k_dense_replace", default=1, minimum=0)
    if first_k_dense_replace > num_hidden_layers:
        raise ValueError("GLM-4 MoE first_k_dense_replace cannot exceed num_hidden_layers")

    num_attention_heads = _int_field(raw, "num_attention_heads", default=96)
    num_key_value_heads = _int_field(raw, "num_key_value_heads", default=8)
    if num_attention_heads % num_key_value_heads != 0:
        raise ValueError("GLM-4 MoE num_attention_heads must be divisible by num_key_value_heads")

    if "head_dim" in raw and raw["head_dim"] is not None:
        head_dim = _int_field(raw, "head_dim")
    else:
        if "head_dim" in raw and raw["head_dim"] is None:
            raise ValueError("GLM-4 MoE head_dim must not be null")
        head_dim = hidden_size // num_attention_heads
        if head_dim < 1:
            raise ValueError("GLM-4 MoE derived head_dim must be positive")
    if num_attention_heads * head_dim > _INT32_MAX:
        raise ValueError("GLM-4 MoE attention projection width overflows int32")

    max_position_embeddings = _int_field(raw, "max_position_embeddings", default=131072)
    rms_norm_eps = _number_field(raw, "rms_norm_eps", default=1e-5)
    rope_theta, rotary_dim = _parse_rope(raw, head_dim)
    attention_bias = _bool_field(raw, "attention_bias", default=False)
    use_qk_norm = _bool_field(raw, "use_qk_norm", default=False)
    tie_word_embeddings = _bool_field(raw, "tie_word_embeddings", default=False)

    if "n_routed_experts" in raw and "num_local_experts" in raw:
        n_routed_experts = _int_field(raw, "n_routed_experts")
        alias_experts = _int_field(raw, "num_local_experts")
        if n_routed_experts != alias_experts:
            raise ValueError("GLM-4 MoE n_routed_experts and num_local_experts must not conflict")
    elif "num_local_experts" in raw:
        n_routed_experts = _int_field(raw, "num_local_experts")
    else:
        n_routed_experts = _int_field(raw, "n_routed_experts", default=128)
    n_shared_experts = _int_field(raw, "n_shared_experts", default=1, minimum=0)
    num_experts_per_tok = _int_field(raw, "num_experts_per_tok", default=8)
    if num_experts_per_tok > n_routed_experts:
        raise ValueError("GLM-4 MoE num_experts_per_tok cannot exceed n_routed_experts")
    if num_experts_per_tok > _TRT_TOPK_MAX:
        raise ValueError(
            f"GLM-4 MoE num_experts_per_tok exceeds TensorRT TopK limit ({_TRT_TOPK_MAX})"
        )
    n_group = _int_field(raw, "n_group", default=1)
    topk_group = _int_field(raw, "topk_group", default=1)
    if n_routed_experts % n_group != 0 or topk_group > n_group:
        raise ValueError("GLM-4 MoE expert grouping geometry is invalid")
    if n_group > 1 and topk_group < n_group and topk_group > _TRT_TOPK_MAX:
        raise ValueError(f"GLM-4 MoE topk_group exceeds TensorRT TopK limit ({_TRT_TOPK_MAX})")
    experts_per_group = n_routed_experts // n_group
    if n_group > 1 and experts_per_group < 2:
        raise ValueError("GLM-4 MoE grouped routing requires at least 2 experts per group")
    if topk_group * experts_per_group < num_experts_per_tok:
        raise ValueError("GLM-4 MoE selected expert groups contain fewer than top_k experts")
    if 2 * moe_intermediate_size > _INT32_MAX:
        raise ValueError("GLM-4 MoE packed expert intermediate width overflows int32")
    if n_shared_experts * moe_intermediate_size > _INT32_MAX:
        raise ValueError("GLM-4 MoE shared expert intermediate width overflows int32")

    norm_topk_prob = _bool_field(raw, "norm_topk_prob", default=True)
    routed_scaling_factor = _number_field(raw, "routed_scaling_factor", default=1.0)
    num_nextn_predict_layers = _int_field(raw, "num_nextn_predict_layers", default=0, minimum=0)

    if "eos_token_id" in raw and raw["eos_token_id"] is None:
        raise ValueError("GLM-4 MoE config.json eos_token_id must not be null")
    cfg_eos = (
        _parse_eos_ids(raw["eos_token_id"], vocab_size, "config.json")
        if "eos_token_id" in raw
        else None
    )
    gen_path = model_dir / "generation_config.json"
    if gen_path.is_file():
        generation = decode_object(gen_path.read_text(encoding="utf-8"))
        if "eos_token_id" in generation:
            if generation["eos_token_id"] is None:
                raise ValueError("GLM-4 MoE generation_config.json eos_token_id must not be null")
            gen_eos = _parse_eos_ids(
                generation["eos_token_id"], vocab_size, "generation_config.json"
            )
            if cfg_eos is not None and cfg_eos != gen_eos:
                raise ValueError("GLM-4 MoE generation_config.json disagrees with config.json EOS")
            eos_token_ids = gen_eos
        elif cfg_eos is not None:
            eos_token_ids = cfg_eos
        else:
            raise ValueError(
                "GLM-4 MoE requires eos_token_id in config.json or generation_config.json"
            )
    elif cfg_eos is not None:
        eos_token_ids = cfg_eos
    else:
        raise ValueError("GLM-4 MoE config.json is missing eos_token_id")

    return Glm4MoeConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_intermediate_size=moe_intermediate_size,
        num_hidden_layers=num_hidden_layers,
        first_k_dense_replace=first_k_dense_replace,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=max_position_embeddings,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        rotary_dim=rotary_dim,
        attention_bias=attention_bias,
        use_qk_norm=use_qk_norm,
        tie_word_embeddings=tie_word_embeddings,
        n_routed_experts=n_routed_experts,
        n_shared_experts=n_shared_experts,
        num_experts_per_tok=num_experts_per_tok,
        n_group=n_group,
        topk_group=topk_group,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        num_nextn_predict_layers=num_nextn_predict_layers,
        eos_token_ids=eos_token_ids,
    )
