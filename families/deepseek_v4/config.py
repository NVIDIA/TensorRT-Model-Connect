# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration parsing and validation for DeepSeek-V4 checkpoints."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SLIDING_ATTENTION = "sliding_attention"
COMPRESSED_SPARSE_ATTENTION = "compressed_sparse_attention"
HEAVILY_COMPRESSED_ATTENTION = "heavily_compressed_attention"
VALID_LAYER_TYPES = (
    SLIDING_ATTENTION,
    COMPRESSED_SPARSE_ATTENTION,
    HEAVILY_COMPRESSED_ATTENTION,
)
HASH_MOE = "hash_moe"
TOPK_MOE = "moe"
VALID_MLP_TYPES = (HASH_MOE, TOPK_MOE)
VALID_SCORING_FUNCS = ("sqrtsoftplus", "sigmoid", "softmax")

DEFAULT_MAX_SEQUENCE_LENGTH = 4096
DEFAULT_LAYERS_PER_STAGE = 1

_COMPRESS_RATIO_TO_TYPE = {
    0: SLIDING_ATTENTION,
    4: COMPRESSED_SPARSE_ATTENTION,
    128: HEAVILY_COMPRESSED_ATTENTION,
}


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object while rejecting duplicate keys."""

    def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {path.name}")
            result[key] = value
        return result

    parsed = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)
    if not isinstance(parsed, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return parsed


def _require_int(raw: dict[str, Any], key: str, low: int, high: int) -> int:
    if key not in raw:
        raise ValueError(f"DeepSeek-V4 config is missing required field {key!r}")
    value = raw[key]
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"DeepSeek-V4 config field {key!r} must be an int in [{low}, {high}]")
    return value


def _opt_int(raw: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    if key not in raw:
        return default
    return _require_int(raw, key, low, high)


def _require_float(
    raw: dict[str, Any], key: str, low: float, high: float, *, strict_low: bool = False
) -> float:
    if key not in raw:
        raise ValueError(f"DeepSeek-V4 config is missing required field {key!r}")
    value = raw[key]
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"DeepSeek-V4 config field {key!r} must be a finite number")
    number = float(value)
    if (number <= low if strict_low else number < low) or number > high:
        raise ValueError(f"DeepSeek-V4 config field {key!r} is out of range: {number}")
    return number


def _opt_float(
    raw: dict[str, Any],
    key: str,
    default: float,
    low: float,
    high: float,
    *,
    strict_low: bool = False,
) -> float:
    if key not in raw:
        return default
    return _require_float(raw, key, low, high, strict_low=strict_low)


def _opt_bool(raw: dict[str, Any], key: str, default: bool) -> bool:
    if key not in raw:
        return default
    value = raw[key]
    if type(value) is not bool:
        raise ValueError(f"DeepSeek-V4 config field {key!r} must be a boolean")
    return value


@dataclass(frozen=True)
class RopeConfig:
    rope_type: str
    rope_theta: float
    factor: float
    original_max_position_embeddings: int
    beta_fast: float
    beta_slow: float
    attention_factor: float


@dataclass(frozen=True)
class DeepseekV4Config:
    vocab_size: int
    hidden_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    q_lora_rank: int
    qk_rope_head_dim: int
    o_groups: int
    o_lora_rank: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    scoring_func: str
    norm_topk_prob: bool
    routed_scaling_factor: float
    swiglu_limit: float
    sliding_window: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    rms_norm_eps: float
    max_position_embeddings: int
    layer_types: tuple[str, ...]
    mlp_layer_types: tuple[str, ...]
    csa_compress_rate: int
    hca_compress_rate: int
    main_rope: RopeConfig
    compress_rope: RopeConfig
    quantized: bool
    fp8_block_size: tuple[int, int] | None

    @property
    def num_hash_layers(self) -> int:
        return sum(1 for kind in self.mlp_layer_types if kind == HASH_MOE)

    def compress_rate(self, layer: int) -> int:
        kind = self.layer_types[layer]
        if kind == SLIDING_ATTENTION:
            return 0
        if kind == COMPRESSED_SPARSE_ATTENTION:
            return self.csa_compress_rate
        return self.hca_compress_rate

    def stage_ranges(self, layers_per_stage: int = DEFAULT_LAYERS_PER_STAGE) -> list[tuple[int, int]]:
        if layers_per_stage < 1:
            raise ValueError("layers_per_stage must be positive")
        return [
            (start, min(start + layers_per_stage, self.num_hidden_layers))
            for start in range(0, self.num_hidden_layers, layers_per_stage)
        ]


def _parse_layer_types(raw: dict[str, Any], num_layers: int) -> tuple[tuple[str, ...], int, int]:
    has_leg_csa = "compress_rate_csa" in raw and raw["compress_rate_csa"] is not None
    has_leg_hca = "compress_rate_hca" in raw and raw["compress_rate_hca"] is not None
    csa_rate = _opt_int(raw, "compress_rate_csa", 4, 2, 1024)
    hca_rate = _opt_int(raw, "compress_rate_hca", 128, 2, 1024)
    if "compress_rates" in raw and raw["compress_rates"] is not None:
        rates = raw["compress_rates"]
        if not isinstance(rates, dict):
            raise ValueError("DeepSeek-V4 compress_rates must be an object")
        if COMPRESSED_SPARSE_ATTENTION in rates:
            rate_csa = _require_int(rates, COMPRESSED_SPARSE_ATTENTION, 2, 1024)
            if has_leg_csa and rate_csa != csa_rate:
                raise ValueError("DeepSeek-V4 compress_rates conflicts with compress_rate_csa")
            csa_rate = rate_csa
        if HEAVILY_COMPRESSED_ATTENTION in rates:
            rate_hca = _require_int(rates, HEAVILY_COMPRESSED_ATTENTION, 2, 1024)
            if has_leg_hca and rate_hca != hca_rate:
                raise ValueError("DeepSeek-V4 compress_rates conflicts with compress_rate_hca")
            hca_rate = rate_hca

    if "layer_types" in raw and raw["layer_types"] is not None:
        lt = raw["layer_types"]
        if not isinstance(lt, list) or len(lt) != num_layers:
            raise ValueError("DeepSeek-V4 layer_types must match num_hidden_layers")
        if any(not isinstance(item, str) or item not in VALID_LAYER_TYPES for item in lt):
            raise ValueError(f"Unsupported DeepSeek-V4 layer_types entry: {lt}")
        return tuple(lt), csa_rate, hca_rate

    if "compress_ratios" in raw and raw["compress_ratios"] is not None:
        ratios = raw["compress_ratios"]
        if not isinstance(ratios, list) or len(ratios) < num_layers:
            raise ValueError("DeepSeek-V4 compress_ratios must have at least num_hidden_layers items")
        types: list[str] = []
        for entry in ratios[:num_layers]:
            if type(entry) is not int or entry not in _COMPRESS_RATIO_TO_TYPE:
                raise ValueError(f"Unsupported DeepSeek-V4 compress_ratios value: {entry!r}")
            types.append(_COMPRESS_RATIO_TO_TYPE[entry])
        return tuple(types), csa_rate, hca_rate

    interleave = [
        COMPRESSED_SPARSE_ATTENTION if i % 2 else HEAVILY_COMPRESSED_ATTENTION
        for i in range(max(num_layers - 2, 0))
    ]
    return tuple([HEAVILY_COMPRESSED_ATTENTION] * min(num_layers, 2) + interleave), csa_rate, hca_rate


def _parse_mlp_types(raw: dict[str, Any], num_layers: int) -> tuple[str, ...]:
    if "mlp_layer_types" in raw and raw["mlp_layer_types"] is not None:
        mlt = raw["mlp_layer_types"]
        if not isinstance(mlt, list) or len(mlt) != num_layers:
            raise ValueError("DeepSeek-V4 mlp_layer_types must match num_hidden_layers")
        if any(not isinstance(item, str) or item not in VALID_MLP_TYPES for item in mlt):
            raise ValueError(f"Unsupported DeepSeek-V4 mlp_layer_types entry: {mlt}")
        return tuple(mlt)
    num_hash = _opt_int(raw, "num_hash_layers", 3, 0, num_layers)
    return tuple([HASH_MOE] * min(num_layers, num_hash) + [TOPK_MOE] * max(0, num_layers - num_hash))


def _parse_rope_entry(
    entry: dict[str, Any],
    fallback_theta: float,
    max_pos: int,
    expected_factor: float | None = None,
    *,
    nested: bool = False,
) -> RopeConfig:
    rope_type = entry.get("rope_type", entry.get("type", "default"))
    if rope_type not in ("default", "yarn"):
        raise ValueError(f"Unsupported DeepSeek-V4 rope_type: {rope_type!r}")
    if expected_factor is not None and "partial_rotary_factor" in entry and entry["partial_rotary_factor"] is not None:
        nested_factor = _require_float(entry, "partial_rotary_factor", 0.0, 1.0, strict_low=True)
        if not math.isclose(nested_factor, expected_factor, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("Nested rope_parameters partial_rotary_factor disagrees with shared rotary dim")
    theta = _opt_float(entry, "rope_theta", fallback_theta, 1.0, 1e9, strict_low=(rope_type == "yarn"))
    if rope_type == "yarn" and theta <= 1.0:
        raise ValueError(f"DeepSeek-V4 YaRN requires rope_theta > 1.0, got {theta}")
    if rope_type == "default":
        return RopeConfig("default", theta, 1.0, max_pos, 32.0, 1.0, 1.0)
    factor = _require_float(entry, "factor", 1.0, 1024.0, strict_low=True)
    orig = _require_int(entry, "original_max_position_embeddings", 1, max_pos)
    beta_fast = _opt_float(entry, "beta_fast", 32.0, 0.0, 1e6, strict_low=True)
    beta_slow = _opt_float(entry, "beta_slow", 1.0, 0.0, 1e6, strict_low=True)
    truncate = entry.get("truncate", True)
    if type(truncate) is not bool or not truncate:
        raise ValueError(f"DeepSeek-V4 YaRN requires truncate=true, got {truncate!r}")
    # Transformers DeepseekV4Config sets attention_factor=1.0 for legacy rope_scaling, while
    # explicit nested rope_parameters uses YaRN's default 0.1 * ln(factor) + 1.0 when omitted.
    default_attn_factor = (0.1 * math.log(factor) + 1.0) if nested else 1.0
    attn_factor = _opt_float(entry, "attention_factor", default_attn_factor, 0.0, 100.0, strict_low=True)
    if beta_fast <= beta_slow:
        raise ValueError("DeepSeek-V4 YaRN requires beta_fast > beta_slow")
    return RopeConfig("yarn", theta, factor, orig, beta_fast, beta_slow, attn_factor)


def _parse_ropes(
    raw: dict[str, Any], max_pos: int, expected_factor: float
) -> tuple[RopeConfig, RopeConfig]:
    rope_theta = _opt_float(raw, "rope_theta", 10000.0, 1.0, 1e9)
    compress_theta = _opt_float(raw, "compress_rope_theta", 160000.0, 1.0, 1e9)
    params = raw.get("rope_parameters")
    if params is not None:
        if not isinstance(params, dict):
            raise ValueError("DeepSeek-V4 rope_parameters must be an object or null")
        if "main" in params or "compress" in params:
            if not (isinstance(params.get("main"), dict) and isinstance(params.get("compress"), dict)):
                raise ValueError("Nested DeepSeek-V4 rope_parameters must define both 'main' and 'compress' objects")
            return (
                _parse_rope_entry(params["main"], rope_theta, max_pos, expected_factor, nested=True),
                _parse_rope_entry(params["compress"], compress_theta, max_pos, expected_factor, nested=True),
            )
        # Flat rope_parameters: shared rotary config applies to main (default) and compress.
        main = RopeConfig("default", rope_theta, 1.0, max_pos, 32.0, 1.0, 1.0)
        compress = _parse_rope_entry(params, compress_theta, max_pos, expected_factor, nested=False)
        return main, compress
    scaling = raw.get("rope_scaling")
    if scaling is None:
        scaling = {}
    elif not isinstance(scaling, dict):
        raise ValueError("DeepSeek-V4 rope_scaling must be an object or null")
    main = RopeConfig("default", rope_theta, 1.0, max_pos, 32.0, 1.0, 1.0)
    compress = _parse_rope_entry(scaling, compress_theta, max_pos, expected_factor, nested=False)
    return main, compress


def _parse_quantization(raw: dict[str, Any]) -> tuple[bool, tuple[int, int] | None]:
    qcfg = raw.get("quantization_config")
    if qcfg is None:
        if raw.get("expert_dtype") not in (None, "bf16"):
            raise ValueError("DeepSeek-V4 expert_dtype requires a matching quantization_config")
        return False, None
    if not isinstance(qcfg, dict):
        raise ValueError("DeepSeek-V4 quantization_config must be an object")
    expert_dtype = qcfg.get("expert_dtype", raw.get("expert_dtype"))
    block = qcfg.get("weight_block_size")
    if (
        qcfg.get("quant_method") != "fp8"
        or qcfg.get("fmt") != "e4m3"
        or qcfg.get("scale_fmt") != "ue8m0"
        or expert_dtype != "fp4"
        or not isinstance(block, list)
        or len(block) != 2
        or any(type(v) is not int or v <= 0 for v in block)
    ):
        raise ValueError(f"Unsupported DeepSeek-V4 quantization_config: {qcfg}")
    return True, (block[0], block[1])


def _validate_topology(cfg: DeepseekV4Config, raw: dict[str, Any]) -> None:
    model_type = str(raw.get("model_type") or "").strip().lower()
    archs = raw.get("architectures")
    if archs is not None and not isinstance(archs, list):
        raise ValueError("DeepSeek-V4 config architectures must be a list")
    arch_list = archs or []
    if model_type and model_type != "deepseek_v4":
        raise ValueError(f"DeepSeek-V4 config must have model_type='deepseek_v4', got {model_type!r}")
    if not model_type and "DeepseekV4ForCausalLM" not in arch_list:
        raise ValueError("DeepSeek-V4 config must declare model_type='deepseek_v4' or DeepseekV4ForCausalLM")
    if arch_list and "DeepseekV4ForCausalLM" not in arch_list:
        raise ValueError("DeepSeek-V4 config must declare DeepseekV4ForCausalLM")
    if raw.get("hidden_act", "silu") != "silu":
        raise ValueError("DeepSeek-V4 requires hidden_act='silu'")
    if _opt_bool(raw, "attention_bias", False) or _opt_bool(raw, "mlp_bias", False):
        raise ValueError("DeepSeek-V4 does not support attention_bias or mlp_bias")
    if _opt_bool(raw, "tie_word_embeddings", False):
        raise ValueError("DeepSeek-V4 does not support tie_word_embeddings=true")
    if raw.get("topk_method", "noaux_tc") != "noaux_tc":
        raise ValueError(f"Unsupported DeepSeek-V4 topk_method: {raw.get('topk_method')!r}")
    if cfg.num_key_value_heads != 1:
        raise ValueError("DeepSeek-V4 requires num_key_value_heads=1 (shared-KV MQA)")
    if cfg.n_shared_experts != 1:
        raise ValueError("DeepSeek-V4 requires n_shared_experts=1")
    if cfg.num_attention_heads % cfg.o_groups != 0:
        raise ValueError("DeepSeek-V4 num_attention_heads must be divisible by o_groups")
    if cfg.qk_rope_head_dim % 2 != 0 or not 2 <= cfg.qk_rope_head_dim <= cfg.head_dim:
        raise ValueError("DeepSeek-V4 qk_rope_head_dim must be an even integer in [2, head_dim]")
    if cfg.qk_rope_head_dim > cfg.index_head_dim:
        raise ValueError("DeepSeek-V4 qk_rope_head_dim must not exceed index_head_dim")
    if cfg.num_experts_per_tok > cfg.n_routed_experts:
        raise ValueError("DeepSeek-V4 num_experts_per_tok cannot exceed n_routed_experts")
    if cfg.scoring_func not in VALID_SCORING_FUNCS:
        raise ValueError(f"Unsupported DeepSeek-V4 scoring_func: {cfg.scoring_func!r}")
    if not cfg.norm_topk_prob:
        raise ValueError("DeepSeek-V4 requires norm_topk_prob=true to match the pinned reference")
    if not (cfg.rms_norm_eps >= 1e-30 and math.isfinite(math.sqrt(cfg.rms_norm_eps)) and math.sqrt(cfg.rms_norm_eps) > 0.0):
        raise ValueError("DeepSeek-V4 rms_norm_eps underflows FP32")
    if cfg.hc_eps < 1e-30:
        raise ValueError("DeepSeek-V4 hc_eps underflows FP32")
    if cfg.quantized:
        assert cfg.fp8_block_size is not None
        bm, bn = cfg.fp8_block_size
        if (bm, bn) != (128, 128):
            raise ValueError(
                f"Quantized DeepSeek-V4 requires FP8 weight_block_size=[128, 128], got {list(cfg.fp8_block_size)}"
            )
        group_in = cfg.num_attention_heads * cfg.head_dim // cfg.o_groups
        o_inner = cfg.o_groups * cfg.o_lora_rank
        for label, width in (
            ("hidden_size", cfg.hidden_size),
            ("moe_intermediate_size", cfg.moe_intermediate_size),
            ("q_lora_rank", cfg.q_lora_rank),
            ("o_group_in", group_in),
            ("o_inner", o_inner),
        ):
            if width % 128 != 0:
                raise ValueError(
                    f"Quantized DeepSeek-V4 {label}={width} must be divisible by FP8/MXFP4 block width 128"
                )


def load_config(model_dir: Path) -> DeepseekV4Config:
    raw = read_json(model_dir / "config.json")
    num_layers = _require_int(raw, "num_hidden_layers", 1, 256)
    head_dim = _require_int(raw, "head_dim", 2, 2048)
    max_pos = _require_int(raw, "max_position_embeddings", 2, 1 << 24)
    # Match Transformers DeepseekV4Config precedence: explicit partial_rotary_factor > legacy qk_rope_head_dim > default.
    if "partial_rotary_factor" in raw and raw["partial_rotary_factor"] is not None:
        rotary_factor = _require_float(raw, "partial_rotary_factor", 0.0, 1.0, strict_low=True)
        qk_rope_dim = int(head_dim * rotary_factor)
    elif "qk_rope_head_dim" in raw and raw["qk_rope_head_dim"] is not None:
        qk_rope_dim = _require_int(raw, "qk_rope_head_dim", 2, head_dim)
        rotary_factor = qk_rope_dim / head_dim
    else:
        rotary_factor = 64.0 / 512.0
        qk_rope_dim = int(head_dim * rotary_factor)
    layer_types, csa_rate, hca_rate = _parse_layer_types(raw, num_layers)
    mlp_types = _parse_mlp_types(raw, num_layers)
    main_rope, compress_rope = _parse_ropes(raw, max_pos, rotary_factor)
    quantized, fp8_block = _parse_quantization(raw)
    cfg = DeepseekV4Config(
        vocab_size=_require_int(raw, "vocab_size", 1, 1 << 21),
        hidden_size=_require_int(raw, "hidden_size", 2, 65536),
        moe_intermediate_size=_require_int(raw, "moe_intermediate_size", 2, 65536),
        num_hidden_layers=num_layers,
        num_attention_heads=_require_int(raw, "num_attention_heads", 1, 1024),
        num_key_value_heads=_opt_int(raw, "num_key_value_heads", 1, 1, 1024),
        head_dim=head_dim,
        q_lora_rank=_require_int(raw, "q_lora_rank", 2, 65536),
        qk_rope_head_dim=qk_rope_dim,
        o_groups=_require_int(raw, "o_groups", 1, 1024),
        o_lora_rank=_require_int(raw, "o_lora_rank", 2, 65536),
        n_routed_experts=_require_int(raw, "n_routed_experts", 1, 4096),
        n_shared_experts=_opt_int(raw, "n_shared_experts", 1, 1, 64),
        num_experts_per_tok=_require_int(raw, "num_experts_per_tok", 1, 256),
        scoring_func=str(raw.get("scoring_func", "sqrtsoftplus")),
        norm_topk_prob=_opt_bool(raw, "norm_topk_prob", True),
        routed_scaling_factor=_opt_float(raw, "routed_scaling_factor", 1.5, 0.0, 1e4),
        swiglu_limit=_opt_float(raw, "swiglu_limit", 10.0, 0.0, 1e4),
        sliding_window=_require_int(raw, "sliding_window", 2, 65536),
        index_n_heads=_require_int(raw, "index_n_heads", 1, 1024),
        index_head_dim=_require_int(raw, "index_head_dim", 2, 2048),
        index_topk=_require_int(raw, "index_topk", 1, 65536),
        hc_mult=_require_int(raw, "hc_mult", 1, 64),
        hc_sinkhorn_iters=_opt_int(raw, "hc_sinkhorn_iters", 20, 1, 128),
        hc_eps=_opt_float(raw, "hc_eps", 1e-6, 0.0, 1.0, strict_low=True),
        rms_norm_eps=_opt_float(raw, "rms_norm_eps", 1e-6, 0.0, 1.0, strict_low=True),
        max_position_embeddings=max_pos,
        layer_types=layer_types,
        mlp_layer_types=mlp_types,
        csa_compress_rate=csa_rate,
        hca_compress_rate=hca_rate,
        main_rope=main_rope,
        compress_rope=compress_rope,
        quantized=quantized,
        fp8_block_size=fp8_block,
    )
    _validate_topology(cfg, raw)
    return cfg
