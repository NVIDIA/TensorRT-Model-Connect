# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the Zaya CCA + cross-layer EDA MoE causal LM configuration."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


HYBRID = "hybrid"
HYBRID_SLIDING = "hybrid_sliding"
MAX_SEQUENCE_LENGTH = 8192
MAX_PLAN_BYTES = 258 << 30
_FP32_MIN_NORMAL = 2.0**-126
_FP32_MAX = 3.402823466e38

_DEFAULT_ROPE_PARAMETERS = {
    HYBRID: {
        "rope_type": "default",
        "rope_theta": 5_000_000.0,
        "partial_rotary_factor": 0.5,
    },
    HYBRID_SLIDING: {
        "rope_type": "default",
        "rope_theta": 10_000.0,
        "partial_rotary_factor": 0.5,
    },
}


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must hold a JSON object")
    return value


def _integer(raw: dict, key: str, minimum: int = 1, maximum: int = 2**31 - 1, *, default=None):
    if key not in raw:
        if default is None:
            raise ValueError(f"missing required integer field {key!r}")
        value = default
    else:
        value = raw[key]
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer in [{minimum}, {maximum}]")
    return value


def _positive_float(raw: dict, key: str, *, default=None) -> float:
    if key not in raw:
        if default is None:
            raise ValueError(f"missing required numeric field {key!r}")
        value = default
    else:
        value = raw[key]
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not _FP32_MIN_NORMAL <= float(value) <= _FP32_MAX
    ):
        raise ValueError(f"{key} must be a finite positive normal FP32 number")
    return float(value)


def _exact_bool(raw: dict, key: str, expected: bool, *, default: bool) -> None:
    value = raw[key] if key in raw else default
    if type(value) is not bool or value is not expected:
        raise ValueError(f"{key} must be {expected!r}")


@dataclass(frozen=True)
class RopeConfig:
    rope_theta: float
    partial_rotary_factor: float
    rotary_dim: int


@dataclass(frozen=True)
class ZayaConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    router_hidden_size: int
    cca_time0: int
    cca_time1: int
    layer_types: tuple[str, ...]
    sliding_window: int | None
    rope_by_layer_type: dict[str, RopeConfig]
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int | None

    @property
    def attention_width(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def conv_channels(self) -> int:
        return self.attention_width + self.kv_width

    @property
    def conv_kernel_size(self) -> int:
        return (self.cca_time0 - 1) + (self.cca_time1 - 1)

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads


def _parse_rope_entry(entry: object, head_dim: int, layer_type: str) -> RopeConfig:
    if not isinstance(entry, dict):
        raise ValueError(f"rope_parameters[{layer_type!r}] must be a JSON object")
    allowed = {"rope_type", "rope_theta", "partial_rotary_factor"}
    extra = set(entry) - allowed
    if extra:
        raise ValueError(f"unsupported rope_parameters[{layer_type!r}] keys: {sorted(extra)}")
    rope_type = entry.get("rope_type", "default")
    if type(rope_type) is not str or rope_type != "default":
        raise ValueError(f"rope_parameters[{layer_type!r}].rope_type must be 'default'")
    theta = _positive_float(entry, "rope_theta")
    if theta < 1.0:
        raise ValueError(f"rope_parameters[{layer_type!r}].rope_theta must be at least 1.0")
    factor = _positive_float(entry, "partial_rotary_factor", default=1.0)
    if not 0.0 < factor <= 1.0:
        raise ValueError(f"rope_parameters[{layer_type!r}].partial_rotary_factor must be in (0, 1]")
    rotary_dim = int(head_dim * factor)
    if rotary_dim < 2 or rotary_dim > head_dim or rotary_dim % 2 != 0:
        raise ValueError(
            f"rope_parameters[{layer_type!r}] produces invalid rotary_dim {rotary_dim} "
            f"for head_dim {head_dim}"
        )
    return RopeConfig(
        rope_theta=theta,
        partial_rotary_factor=factor,
        rotary_dim=rotary_dim,
    )


def parse_config(raw: dict) -> ZayaConfig:
    if raw.get("model_type") != "zaya":
        raise ValueError("model_type must be 'zaya'")
    architectures = raw.get("architectures")
    if architectures != ["ZayaForCausalLM"]:
        raise ValueError("architectures must be ['ZayaForCausalLM']")

    for dtype_key in ("dtype", "torch_dtype"):
        if dtype_key in raw:
            if raw[dtype_key] != "bfloat16":
                raise ValueError(f"{dtype_key} must be 'bfloat16'")

    hidden_act = raw.get("hidden_act", "silu")
    if type(hidden_act) is not str or hidden_act != "silu":
        raise ValueError("hidden_act must be 'silu'")

    _exact_bool(raw, "attention_bias", False, default=False)
    _exact_bool(raw, "lm_head_bias", False, default=False)
    _exact_bool(raw, "tie_word_embeddings", True, default=True)
    _exact_bool(raw, "use_cache", True, default=True)

    dropout = raw.get("attention_dropout", 0.0)
    if type(dropout) not in (int, float) or not math.isfinite(dropout) or float(dropout) != 0.0:
        raise ValueError("attention_dropout must be 0.0")

    if raw.get("quantization_config") is not None:
        raise ValueError("quantization_config is not supported for Zaya")
    if "rope_scaling" in raw and raw["rope_scaling"] is not None:
        raise ValueError("rope_scaling is not supported for Zaya")

    vocab_size = _integer(raw, "vocab_size", minimum=256, maximum=1 << 20, default=262272)
    hidden_size = _integer(raw, "hidden_size", minimum=16, maximum=65536, default=2048)
    num_layers = _integer(raw, "num_hidden_layers", minimum=1, maximum=256, default=40)
    num_heads = _integer(raw, "num_attention_heads", minimum=1, maximum=256, default=8)
    num_kv_heads = _integer(raw, "num_key_value_heads", minimum=1, maximum=num_heads, default=2)
    head_dim = _integer(raw, "head_dim", minimum=2, maximum=256, default=128)
    if head_dim % 2 != 0 or num_heads % num_kv_heads != 0:
        raise ValueError("head_dim must be even and num_attention_heads divisible by kv heads")
    if (num_kv_heads * head_dim) % 2 != 0:
        raise ValueError("kv_width must be even for split current/delayed value projections")

    max_pos = _integer(raw, "max_position_embeddings", minimum=2, default=131072)
    rms_norm_eps = _positive_float(raw, "rms_norm_eps", default=1e-5)
    moe_inner = _integer(raw, "moe_intermediate_size", minimum=1, maximum=65536, default=2048)
    num_experts = _integer(raw, "num_experts", minimum=1, maximum=1024, default=16)
    top_k = _integer(raw, "num_experts_per_tok", minimum=1, maximum=1, default=1)
    router_hidden = _integer(raw, "router_hidden_size", minimum=1, maximum=65536, default=256)
    cca_time0 = _integer(raw, "cca_time0", minimum=1, maximum=16, default=2)
    cca_time1 = _integer(raw, "cca_time1", minimum=1, maximum=16, default=2)

    if "layer_types" not in raw:
        layer_types = tuple([HYBRID] * num_layers)
    else:
        raw_layer_types = raw["layer_types"]
        if (
            not isinstance(raw_layer_types, list)
            or len(raw_layer_types) != num_layers
            or any(
                type(lt) is not str or lt not in (HYBRID, HYBRID_SLIDING) for lt in raw_layer_types
            )
        ):
            raise ValueError("layer_types must list 'hybrid' or 'hybrid_sliding' for every layer")
        layer_types = tuple(raw_layer_types)

    raw_window = raw.get("sliding_window")
    if raw_window is None:
        if HYBRID_SLIDING in layer_types:
            raise ValueError("sliding_window must be set when layer_types includes hybrid_sliding")
        sliding_window = None
    else:
        if type(raw_window) is not int or not 1 <= raw_window <= max_pos:
            raise ValueError(f"sliding_window must be an integer in [1, {max_pos}]")
        sliding_window = raw_window

    if "rope_parameters" not in raw:
        rope_source = _DEFAULT_ROPE_PARAMETERS
    else:
        raw_rope = raw["rope_parameters"]
        if not isinstance(raw_rope, dict):
            raise ValueError("rope_parameters must be a JSON object")
        allowed_top = {HYBRID, HYBRID_SLIDING, "rope_type"}
        extra_top = set(raw_rope) - allowed_top
        if extra_top:
            raise ValueError(f"unsupported rope_parameters keys: {sorted(extra_top)}")
        if "rope_type" in raw_rope:
            if raw_rope["rope_type"] != "default":
                raise ValueError("rope_parameters.rope_type must be 'default'")
        rope_source = raw_rope

    rope_by_layer_type: dict[str, RopeConfig] = {}
    for layer_type in sorted(set(layer_types)):
        if layer_type not in rope_source:
            raise ValueError(f"rope_parameters is missing entry for layer_type {layer_type!r}")
        rope_by_layer_type[layer_type] = _parse_rope_entry(
            rope_source[layer_type], head_dim, layer_type
        )

    if "partial_rotary_factor" in raw:
        top_factor = _positive_float(raw, "partial_rotary_factor")
        if not 0.0 < top_factor <= 1.0:
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        for layer_type, rope_cfg in rope_by_layer_type.items():
            if rope_cfg.partial_rotary_factor != top_factor:
                raise ValueError(
                    f"partial_rotary_factor ({top_factor}) conflicts with "
                    f"rope_parameters[{layer_type!r}].partial_rotary_factor "
                    f"({rope_cfg.partial_rotary_factor})"
                )

    bos_token_id = _integer(raw, "bos_token_id", minimum=0, maximum=vocab_size - 1, default=2)
    eos_token_id = _integer(raw, "eos_token_id", minimum=0, maximum=vocab_size - 1, default=106)
    raw_pad = raw.get("pad_token_id", 0)
    if raw_pad is None:
        pad_token_id = None
    elif type(raw_pad) is not int or not 0 <= raw_pad < vocab_size:
        raise ValueError(f"pad_token_id must be None or an integer in [0, {vocab_size - 1}]")
    else:
        pad_token_id = raw_pad

    data = ZayaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=max_pos,
        rms_norm_eps=rms_norm_eps,
        moe_intermediate_size=moe_inner,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        router_hidden_size=router_hidden,
        cca_time0=cca_time0,
        cca_time1=cca_time1,
        layer_types=layer_types,
        sliding_window=sliding_window,
        rope_by_layer_type=rope_by_layer_type,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )

    largest_tensor = max(
        vocab_size * hidden_size,
        data.attention_width * hidden_size,
        data.kv_width * hidden_size,
        router_hidden * hidden_size,
        router_hidden * router_hidden,
        (num_experts + 1) * router_hidden,
        num_experts * 2 * moe_inner * hidden_size,
        data.conv_channels * head_dim * cca_time1,
    )
    if largest_tensor >= 2**31:
        raise ValueError("checkpoint weight dimensions exceed the TensorRT tensor volume limit")

    per_layer = (
        10 * hidden_size
        + (data.attention_width + 2 * data.kv_width + data.attention_width) * hidden_size
        + data.conv_channels * (cca_time0 + 1 + head_dim * cca_time1 + 1)
        + num_kv_heads
        + router_hidden * (hidden_size + 1 + 1 + 2 * router_hidden + 3)
        + (num_experts + 1) * (router_hidden + 1)
        + num_experts * 3 * moe_inner * hidden_size
    )
    total_params = (vocab_size + 3) * hidden_size + num_layers * per_layer
    if 2 * total_params > MAX_PLAN_BYTES:
        raise ValueError("BF16 checkpoint weights exceed the native plan limit")
    return data
