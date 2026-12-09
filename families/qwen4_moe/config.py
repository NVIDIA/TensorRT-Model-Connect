# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration parsing and validation for Qwen4-MoE checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"qwen4_moe {name} must be a JSON object")
    return value


def _require_int(
    mapping: dict[str, Any],
    key: str,
    *,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
    allow_absent: bool = False,
) -> int:
    if key not in mapping:
        if allow_absent and default is not None:
            value = default
        else:
            raise ValueError(f"qwen4_moe config is missing required integer field '{key}'")
    else:
        value = mapping[key]
        if type(value) is not int:
            raise ValueError(f"qwen4_moe config field '{key}' must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"qwen4_moe config field '{key}' must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"qwen4_moe config field '{key}' must be <= {maximum}, got {value}")
    return value


def _require_float(
    mapping: dict[str, Any],
    key: str,
    *,
    default: float | None = None,
    positive: bool = False,
    non_negative: bool = False,
    allow_absent: bool = False,
) -> float:
    if key not in mapping:
        if allow_absent and default is not None:
            value = float(default)
        else:
            raise ValueError(f"qwen4_moe config is missing required float field '{key}'")
    else:
        raw = mapping[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"qwen4_moe config field '{key}' must be numeric, got {raw!r}")
        value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"qwen4_moe config field '{key}' must be finite, got {value!r}")
    if positive and value <= 0.0:
        raise ValueError(f"qwen4_moe config field '{key}' must be positive, got {value!r}")
    if non_negative and value < 0.0:
        raise ValueError(f"qwen4_moe config field '{key}' must be non-negative, got {value!r}")
    return value


def _require_bool(
    mapping: dict[str, Any],
    key: str,
    *,
    default: bool | None = None,
    allow_absent: bool = False,
) -> bool:
    if key not in mapping:
        if allow_absent and default is not None:
            return default
        raise ValueError(f"qwen4_moe config is missing required boolean field '{key}'")
    value = mapping[key]
    if type(value) is not bool:
        raise ValueError(f"qwen4_moe config field '{key}' must be a boolean, got {value!r}")
    return value


def _require_str(
    mapping: dict[str, Any],
    key: str,
    *,
    default: str | None = None,
    allow_absent: bool = False,
) -> str:
    if key not in mapping:
        if allow_absent and default is not None:
            return default
        raise ValueError(f"qwen4_moe config is missing required string field '{key}'")
    value = mapping[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"qwen4_moe config field '{key}' must be a non-empty string")
    return value


def _require_int_list(
    mapping: dict[str, Any],
    key: str,
    *,
    default: tuple[int, ...] | None = None,
    length: int | None = None,
    minimum: int | None = None,
    allow_absent: bool = False,
) -> tuple[int, ...]:
    if key not in mapping:
        if allow_absent and default is not None:
            values = list(default)
        else:
            raise ValueError(f"qwen4_moe config is missing required integer list '{key}'")
    else:
        raw = mapping[key]
        if not isinstance(raw, list) or any(type(item) is not int for item in raw):
            raise ValueError(f"qwen4_moe config field '{key}' must be a list of integers")
        values = list(raw)
    if length is not None and len(values) != length:
        raise ValueError(f"qwen4_moe config field '{key}' must have length {length}")
    if minimum is not None and any(item < minimum for item in values):
        raise ValueError(f"qwen4_moe config field '{key}' entries must be >= {minimum}")
    return tuple(values)


def _load_json_strict(path: Path) -> dict[str, Any]:
    """Load a JSON object rejecting duplicate keys."""

    def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k, v in pairs:
            if k in result:
                raise ValueError(f"Duplicate JSON key {k!r} in {path.name}")
            result[k] = v
        return result

    parsed = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_pairs)
    return _require_mapping(parsed, path.name)


@dataclass(frozen=True)
class Qwen4MoeTextConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hidden_act: str
    max_position_embeddings: int
    rms_norm_eps: float
    tie_word_embeddings: bool
    attention_bias: bool
    layer_types: tuple[str, ...]
    hc_count: int
    hc_lowrank: int
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    output_gate_type: str
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_eos_token_id: int
    rope_theta: float
    partial_rotary_factor: float
    mrope_section: tuple[int, int, int]
    mrope_interleaved: bool

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_head_dim(self) -> int:
        return self.ple_embed_dim // self.ngram_heads

    @property
    def ple_conv_state_len(self) -> int:
        return (self.ple_conv_kernel_size - 1) * self.ngram_size

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Qwen4MoeTextConfig:
        raw = _require_mapping(raw, "text_config")
        if raw.get("model_type") not in (None, "qwen4_moe_text"):
            raise ValueError(f"Unsupported qwen4_moe text model_type: {raw.get('model_type')!r}")
        vocab_size = _require_int(raw, "vocab_size", default=248320, minimum=1, allow_absent=True)
        hidden_size = _require_int(raw, "hidden_size", default=2048, minimum=1, allow_absent=True)
        num_hidden_layers = _require_int(
            raw, "num_hidden_layers", default=40, minimum=1, allow_absent=True
        )
        num_attention_heads = _require_int(
            raw, "num_attention_heads", default=16, minimum=1, allow_absent=True
        )
        num_key_value_heads = _require_int(
            raw, "num_key_value_heads", default=2, minimum=1, allow_absent=True
        )
        head_dim = _require_int(raw, "head_dim", default=256, minimum=2, allow_absent=True)
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        hidden_act = _require_str(raw, "hidden_act", default="silu", allow_absent=True)
        if hidden_act != "silu":
            raise ValueError(f"qwen4_moe supports hidden_act='silu' only, got {hidden_act!r}")
        max_pos = _require_int(
            raw, "max_position_embeddings", default=32768, minimum=4, allow_absent=True
        )
        rms_norm_eps = _require_float(
            raw, "rms_norm_eps", default=1e-6, positive=True, allow_absent=True
        )
        tie_word_embeddings = _require_bool(
            raw, "tie_word_embeddings", default=False, allow_absent=True
        )
        attention_bias = _require_bool(raw, "attention_bias", default=False, allow_absent=True)
        if attention_bias:
            raise ValueError("qwen4_moe does not support attention_bias=True")

        if "layer_types" not in raw:
            interval = _require_int(
                raw, "full_attention_interval", default=4, minimum=1, allow_absent=True
            )
            layer_types = tuple(
                "linear_attention" if (i + 1) % interval else "full_attention"
                for i in range(num_hidden_layers)
            )
        else:
            raw_layers = raw["layer_types"]
            if not isinstance(raw_layers, list) or len(raw_layers) != num_hidden_layers:
                raise ValueError("qwen4_moe layer_types must be a list of length num_hidden_layers")
            normalized: list[str] = []
            for entry in raw_layers:
                if entry == "linear_attention":
                    normalized.append("linear_attention")
                elif entry in ("full_attention", "indexed_attention"):
                    normalized.append("full_attention")
                else:
                    raise ValueError(f"Unsupported qwen4_moe layer type: {entry!r}")
            layer_types = tuple(normalized)

        hc_count = _require_int(raw, "hc_count", default=4, minimum=2, allow_absent=True)
        hc_lowrank = _require_int(raw, "hc_lowrank", default=320, minimum=1, allow_absent=True)

        linear_conv_kernel_dim = _require_int(
            raw, "linear_conv_kernel_dim", default=4, minimum=2, allow_absent=True
        )
        linear_key_head_dim = _require_int(
            raw, "linear_key_head_dim", default=128, minimum=1, allow_absent=True
        )
        linear_value_head_dim = _require_int(
            raw, "linear_value_head_dim", default=128, minimum=1, allow_absent=True
        )
        linear_num_key_heads = _require_int(
            raw, "linear_num_key_heads", default=16, minimum=1, allow_absent=True
        )
        linear_num_value_heads = _require_int(
            raw, "linear_num_value_heads", default=32, minimum=1, allow_absent=True
        )
        if linear_num_value_heads % linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")

        raw_gate = raw.get("output_gate_type")
        output_gate_type = hidden_act if raw_gate is None else _require_str(raw, "output_gate_type")
        if output_gate_type not in ("sigmoid", "silu"):
            raise ValueError(f"Unsupported qwen4_moe output_gate_type: {output_gate_type!r}")

        num_experts = _require_int(raw, "num_experts", default=512, minimum=1, allow_absent=True)
        num_experts_per_tok = _require_int(
            raw,
            "num_experts_per_tok",
            default=10,
            minimum=1,
            maximum=num_experts,
            allow_absent=True,
        )
        moe_inter = _require_int(
            raw, "moe_intermediate_size", default=512, minimum=1, allow_absent=True
        )
        shared_inter = _require_int(
            raw, "shared_expert_intermediate_size", default=512, minimum=1, allow_absent=True
        )
        norm_topk_prob = _require_bool(raw, "norm_topk_prob", default=True, allow_absent=True)

        indexer_n_heads = _require_int(
            raw, "indexer_n_heads", default=4, minimum=1, allow_absent=True
        )
        indexer_kv_heads = _require_int(
            raw, "indexer_kv_heads", default=1, minimum=1, allow_absent=True
        )
        if indexer_kv_heads != 1:
            raise ValueError(f"qwen4_moe QSA requires indexer_kv_heads=1, got {indexer_kv_heads}")
        indexer_head_dim = _require_int(
            raw, "indexer_head_dim", default=256, minimum=2, allow_absent=True
        )
        indexer_budget = _require_int(
            raw, "indexer_budget", default=2048, minimum=1, allow_absent=True
        )
        indexer_compress_ratio = _require_int(
            raw, "indexer_compress_ratio", default=4, minimum=1, allow_absent=True
        )
        if indexer_budget % indexer_compress_ratio != 0:
            raise ValueError("indexer_budget must be divisible by indexer_compress_ratio")

        rope_raw = raw.get("rope_parameters")
        rope = _require_mapping(rope_raw, "text_config.rope_parameters") if rope_raw is not None else {}
        rope_type = _require_str(rope, "rope_type", default="default", allow_absent=True)
        if rope_type != "default":
            raise ValueError(f"qwen4_moe supports rope_type='default' only, got {rope_type!r}")
        rope_theta = _require_float(
            rope,
            "rope_theta",
            default=raw.get("rope_theta", 10000000.0),
            positive=True,
            allow_absent=True,
        )
        partial_rotary_factor = _require_float(
            rope,
            "partial_rotary_factor",
            default=raw.get("partial_rotary_factor", 0.25),
            positive=True,
            allow_absent=True,
        )
        if partial_rotary_factor > 1.0:
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        rotary_dim = int(head_dim * partial_rotary_factor)
        if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim != head_dim * partial_rotary_factor:
            raise ValueError(
                f"head_dim * partial_rotary_factor must be a positive even integer, got {rotary_dim}"
            )
        if rotary_dim > indexer_head_dim:
            raise ValueError(
                f"rotary_dim ({rotary_dim}) must not exceed indexer_head_dim ({indexer_head_dim})"
            )
        mrope_interleaved = _require_bool(
            rope, "mrope_interleaved", default=True, allow_absent=True
        )
        if not mrope_interleaved:
            raise ValueError("qwen4_moe supports mrope_interleaved=True only")
        mrope_sec = _require_int_list(
            rope, "mrope_section", default=(11, 11, 10), length=3, minimum=1, allow_absent=True
        )
        if sum(mrope_sec) != rotary_dim // 2:
            raise ValueError(
                f"sum(mrope_section)={sum(mrope_sec)} must equal rotary_dim // 2 ({rotary_dim // 2})"
            )
        if not (mrope_sec[0] >= mrope_sec[1] >= mrope_sec[2]):
            raise ValueError(f"Unsupported mrope_section ordering: {mrope_sec}")

        if "ple_layer_ids" not in raw or raw["ple_layer_ids"] is None:
            ple_layer_ids: tuple[int, ...] = ()
        else:
            ple_layer_ids = _require_int_list(raw, "ple_layer_ids", minimum=1)
            if len(ple_layer_ids) != len(set(ple_layer_ids)):
                raise ValueError("ple_layer_ids must not contain duplicates")
            ple_layer_ids = tuple(sorted(ple_layer_ids))
        if len(ple_layer_ids) > 1:
            raise ValueError(f"qwen4_moe supports at most one PLE layer, got {ple_layer_ids}")
        for lid in ple_layer_ids:
            if lid > num_hidden_layers:
                raise ValueError(f"ple_layer_ids entry {lid} exceeds num_hidden_layers")
            if layer_types[lid - 1] != "linear_attention":
                raise ValueError(f"PLE layer {lid} must be a linear_attention layer")

        ple_embed_dim = (
            hidden_size
            if "ple_embed_dim" not in raw or raw["ple_embed_dim"] is None
            else _require_int(raw, "ple_embed_dim", minimum=1)
        )
        ple_conv_kernel_size = _require_int(
            raw, "ple_conv_kernel_size", default=4, minimum=2, allow_absent=True
        )
        ngram_size = _require_int(raw, "ngram_size", default=3, minimum=2, allow_absent=True)
        heads_per_ngram = _require_int(
            raw, "heads_per_ngram", default=8, minimum=1, allow_absent=True
        )
        if ple_layer_ids:
            if ngram_size != 3:
                raise ValueError(f"qwen4_moe PLE supports ngram_size=3 only, got {ngram_size}")
            ngram_heads = (ngram_size - 1) * heads_per_ngram
            if ple_embed_dim % ngram_heads != 0:
                raise ValueError(
                    f"ple_embed_dim ({ple_embed_dim}) must be divisible by ngram_heads ({ngram_heads})"
                )

        raw_eos = raw.get("eos_token_id")
        if type(raw_eos) is int:
            ngram_eos = raw_eos
        elif isinstance(raw_eos, list) and raw_eos and type(raw_eos[0]) is int:
            ngram_eos = raw_eos[0]
        elif not ple_layer_ids:
            ngram_eos = 0
        else:
            raise ValueError("qwen4_moe text_config.eos_token_id is required when PLE is enabled")
        if not 0 <= ngram_eos < vocab_size:
            raise ValueError(f"text_config.eos_token_id ({ngram_eos}) outside [0, {vocab_size})")

        return cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            hidden_act=hidden_act,
            max_position_embeddings=max_pos,
            rms_norm_eps=rms_norm_eps,
            tie_word_embeddings=tie_word_embeddings,
            attention_bias=attention_bias,
            layer_types=layer_types,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            linear_conv_kernel_dim=linear_conv_kernel_dim,
            linear_key_head_dim=linear_key_head_dim,
            linear_value_head_dim=linear_value_head_dim,
            linear_num_key_heads=linear_num_key_heads,
            linear_num_value_heads=linear_num_value_heads,
            output_gate_type=output_gate_type,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_inter,
            shared_expert_intermediate_size=shared_inter,
            norm_topk_prob=norm_topk_prob,
            indexer_n_heads=indexer_n_heads,
            indexer_kv_heads=indexer_kv_heads,
            indexer_head_dim=indexer_head_dim,
            indexer_budget=indexer_budget,
            indexer_compress_ratio=indexer_compress_ratio,
            ple_layer_ids=ple_layer_ids,
            ple_embed_dim=ple_embed_dim,
            ple_conv_kernel_size=ple_conv_kernel_size,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            ngram_eos_token_id=ngram_eos,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            mrope_section=(mrope_sec[0], mrope_sec[1], mrope_sec[2]),
            mrope_interleaved=mrope_interleaved,
        )


@dataclass(frozen=True)
class Qwen4MoeVisionConfig:
    depth: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    in_channels: int
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    out_hidden_size: int
    num_position_embeddings: int
    hidden_act: str
    rope_theta: float

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_width(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size

    @property
    def merge_unit(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def grid_side(self) -> int:
        return math.isqrt(self.num_position_embeddings)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], text_hidden: int) -> Qwen4MoeVisionConfig:
        raw = _require_mapping(raw, "vision_config")
        if raw.get("model_type") not in (None, "qwen4_moe_vision", "qwen4_moe"):
            raise ValueError(f"Unsupported qwen4_moe vision model_type: {raw.get('model_type')!r}")
        depth = _require_int(raw, "depth", default=27, minimum=1, allow_absent=True)
        hidden_size = _require_int(raw, "hidden_size", default=1152, minimum=4, allow_absent=True)
        intermediate = _require_int(
            raw, "intermediate_size", default=4304, minimum=1, allow_absent=True
        )
        num_heads = _require_int(raw, "num_heads", default=16, minimum=1, allow_absent=True)
        if hidden_size % num_heads != 0:
            raise ValueError("vision hidden_size must be divisible by num_heads")
        head_dim = hidden_size // num_heads
        if head_dim % 4 != 0:
            raise ValueError(f"vision head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE")
        in_channels = _require_int(raw, "in_channels", default=3, minimum=1, allow_absent=True)
        if in_channels != 3:
            raise ValueError(f"qwen4_moe supports RGB vision inputs (in_channels=3), got {in_channels}")
        patch_size = _require_int(raw, "patch_size", default=16, minimum=1, allow_absent=True)
        merge_size = _require_int(
            raw, "spatial_merge_size", default=2, minimum=1, allow_absent=True
        )
        temporal = _require_int(
            raw, "temporal_patch_size", default=2, minimum=1, allow_absent=True
        )
        out_hidden = _require_int(
            raw, "out_hidden_size", default=text_hidden, minimum=1, allow_absent=True
        )
        if out_hidden != text_hidden:
            raise ValueError(
                f"vision out_hidden_size ({out_hidden}) must match text hidden_size ({text_hidden})"
            )
        num_pos = _require_int(
            raw, "num_position_embeddings", default=2304, minimum=1, allow_absent=True
        )
        side = math.isqrt(num_pos)
        if side * side != num_pos:
            raise ValueError(f"num_position_embeddings ({num_pos}) must be a perfect square")
        hidden_act = _require_str(
            raw, "hidden_act", default="gelu_pytorch_tanh", allow_absent=True
        )
        if hidden_act not in ("gelu_pytorch_tanh", "gelu"):
            raise ValueError(f"Unsupported qwen4_moe vision hidden_act: {hidden_act!r}")
        deepstack = raw.get("deepstack_visual_indexes", [])
        if deepstack:
            raise ValueError(f"qwen4_moe does not support deepstack_visual_indexes={deepstack!r}")
        rope_raw = raw.get("rope_parameters")
        rope = _require_mapping(rope_raw, "vision_config.rope_parameters") if rope_raw is not None else {}
        rope_type = _require_str(rope, "rope_type", default="axial", allow_absent=True)
        if rope_type != "axial":
            raise ValueError(f"qwen4_moe vision supports axial RoPE only, got {rope_type!r}")
        rope_theta = _require_float(
            rope, "rope_theta", default=10000.0, positive=True, allow_absent=True
        )
        return cls(
            depth=depth,
            hidden_size=hidden_size,
            intermediate_size=intermediate,
            num_heads=num_heads,
            in_channels=in_channels,
            patch_size=patch_size,
            spatial_merge_size=merge_size,
            temporal_patch_size=temporal,
            out_hidden_size=out_hidden,
            num_position_embeddings=num_pos,
            hidden_act=hidden_act,
            rope_theta=rope_theta,
        )


@dataclass(frozen=True)
class VisualProcessorConfig:
    image_min_pixels: int
    image_max_pixels: int
    video_min_pixels: int
    video_max_pixels: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]


@dataclass(frozen=True)
class Qwen4MoeConfig:
    text: Qwen4MoeTextConfig
    vision: Qwen4MoeVisionConfig
    image_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    eos_token_ids: tuple[int, ...]
    visual_processor: VisualProcessorConfig
    mixed_nvfp4: bool = False


def _parse_rgb_stats(raw: dict[str, Any], key: str, default: list[float]) -> tuple[float, float, float]:
    values = raw.get(key, default)
    if (
        not isinstance(values, list)
        or len(values) != 3
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values)
    ):
        raise ValueError(f"qwen4_moe {key} must be a list of three numbers")
    floats = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in floats):
        raise ValueError(f"qwen4_moe {key} values must be finite")
    if key == "image_std" and min(floats) <= 0.0:
        raise ValueError("qwen4_moe image_std values must be positive")
    return floats  # type: ignore[return-value]


def _parse_pixel_bounds(raw: dict[str, Any], name: str, vision: Qwen4MoeVisionConfig) -> tuple[int, int]:
    if "patch_size" in raw and raw["patch_size"] != vision.patch_size:
        raise ValueError(f"{name} patch_size disagrees with vision_config")
    if "temporal_patch_size" in raw and raw["temporal_patch_size"] != vision.temporal_patch_size:
        raise ValueError(f"{name} temporal_patch_size disagrees with vision_config")
    if "merge_size" in raw and raw["merge_size"] != vision.spatial_merge_size:
        raise ValueError(f"{name} merge_size disagrees with vision_config")
    for bool_key in ("do_resize", "do_rescale", "do_normalize", "do_convert_rgb"):
        if bool_key in raw and raw[bool_key] is not True:
            raise ValueError(f"qwen4_moe {name} requires {bool_key}=True")
    if "rescale_factor" in raw:
        rf = _require_float(raw, "rescale_factor", positive=True)
        if not math.isclose(rf, 1.0 / 255.0, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"qwen4_moe {name} requires rescale_factor=1/255, got {rf}")
    if "resample" in raw and raw["resample"] != 3:
        raise ValueError(f"qwen4_moe {name} supports bicubic resample=3 only")
    size = _require_mapping(raw.get("size", {}), f"{name}.size")
    min_pixels = _require_int(
        size,
        "shortest_edge",
        default=raw.get("min_pixels", 65536),
        minimum=1,
        allow_absent=True,
    )
    max_pixels = _require_int(
        size,
        "longest_edge",
        default=raw.get("max_pixels", 16777216),
        minimum=min_pixels,
        allow_absent=True,
    )
    return min_pixels, max_pixels


def load_config(model_dir: Path) -> Qwen4MoeConfig:
    """Load and validate Qwen4-MoE configuration files from a local snapshot."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise ValueError(f"Missing config.json in {model_dir}")
    raw = _load_json_strict(cfg_path)
    if raw.get("model_type") != "qwen4_moe":
        raise ValueError(f"Expected model_type='qwen4_moe', got {raw.get('model_type')!r}")
    archs = raw.get("architectures")
    if not isinstance(archs, list) or "Qwen4MoeForConditionalGeneration" not in archs:
        raise ValueError(f"Expected Qwen4MoeForConditionalGeneration in architectures, got {archs!r}")
    if raw.get("language_model_only", False) is not False:
        raise ValueError("qwen4_moe does not support language_model_only=True")
    from .support import is_mixed_checkpoint

    mixed = is_mixed_checkpoint(raw)
    if raw.get("quantization_config") is not None and not mixed:
        raise ValueError("Expected an unquantized Qwen4-MoE checkpoint or the documented mixed NVFP4 mapping")

    text = Qwen4MoeTextConfig.from_dict(_require_mapping(raw.get("text_config"), "text_config"))
    vision = Qwen4MoeVisionConfig.from_dict(
        _require_mapping(raw.get("vision_config"), "vision_config"), text.hidden_size
    )
    if raw.get("tie_word_embeddings", text.tie_word_embeddings) != text.tie_word_embeddings:
        raise ValueError("Top-level tie_word_embeddings disagrees with text_config")

    image_token_id = _require_int(
        raw, "image_token_id", default=248056, minimum=0, maximum=text.vocab_size - 1, allow_absent=True
    )
    video_token_id = _require_int(
        raw, "video_token_id", default=248057, minimum=0, maximum=text.vocab_size - 1, allow_absent=True
    )
    vision_start_token_id = _require_int(
        raw,
        "vision_start_token_id",
        default=248053,
        minimum=0,
        maximum=text.vocab_size - 1,
        allow_absent=True,
    )
    vision_end_token_id = _require_int(
        raw,
        "vision_end_token_id",
        default=248054,
        minimum=0,
        maximum=text.vocab_size - 1,
        allow_absent=True,
    )
    if len({image_token_id, video_token_id, vision_start_token_id, vision_end_token_id}) != 4:
        raise ValueError("qwen4_moe visual special token IDs must be distinct")

    gen_path = model_dir / "generation_config.json"
    if not gen_path.is_file():
        raise ValueError(f"Missing generation_config.json in {model_dir}")
    gen = _load_json_strict(gen_path)
    raw_eos = gen.get("eos_token_id")
    if type(raw_eos) is int:
        eos_list = [raw_eos]
    elif isinstance(raw_eos, list) and raw_eos and all(type(x) is int for x in raw_eos):
        eos_list = list(raw_eos)
    else:
        raise ValueError("generation_config.json must specify integer or non-empty int-list eos_token_id")
    if len(eos_list) != len(set(eos_list)):
        raise ValueError("generation_config.json eos_token_id must not contain duplicates")
    if any(not 0 <= x < text.vocab_size for x in eos_list):
        raise ValueError("generation_config.json eos_token_id out of vocabulary range")

    pre_path = model_dir / "preprocessor_config.json"
    if not pre_path.is_file():
        raise ValueError(f"Missing preprocessor_config.json in {model_dir}")
    pre_raw = _load_json_strict(pre_path)
    img_min, img_max = _parse_pixel_bounds(pre_raw, "preprocessor_config.json", vision)
    img_mean = _parse_rgb_stats(pre_raw, "image_mean", [0.5, 0.5, 0.5])
    img_std = _parse_rgb_stats(pre_raw, "image_std", [0.5, 0.5, 0.5])

    vid_path = model_dir / "video_preprocessor_config.json"
    if vid_path.is_file():
        vid_raw = _load_json_strict(vid_path)
        vid_min, vid_max = _parse_pixel_bounds(vid_raw, "video_preprocessor_config.json", vision)
        vid_mean = _parse_rgb_stats(vid_raw, "image_mean", list(img_mean))
        vid_std = _parse_rgb_stats(vid_raw, "image_std", list(img_std))
        if vid_mean != img_mean or vid_std != img_std:
            raise ValueError("video_preprocessor_config.json mean/std must match image preprocessor")
    else:
        vid_min, vid_max = img_min, img_max

    return Qwen4MoeConfig(
        mixed_nvfp4=mixed,
        text=text,
        vision=vision,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        vision_start_token_id=vision_start_token_id,
        vision_end_token_id=vision_end_token_id,
        eos_token_ids=tuple(eos_list),
        visual_processor=VisualProcessorConfig(
            image_min_pixels=img_min,
            image_max_pixels=img_max,
            video_min_pixels=vid_min,
            video_max_pixels=vid_max,
            image_mean=img_mean,
            image_std=img_std,
        ),
    )
