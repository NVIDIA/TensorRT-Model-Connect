# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DBRX decoder topology and checkpoint tensor contract."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


MAX_CAPACITY = 4096
PREFILL_CHUNK = 64
MAX_EOS_IDS = 64
INT32_MAX = (1 << 31) - 1
FLOAT32_MAX = 3.4028234663852886e38
BFLOAT16_MAX = 3.3895313892515355e38
LAYERNORM_EPS = 1e-5


@dataclass(frozen=True)
class Config:
    d_model: int
    ffn_hidden_size: int
    n_heads: int
    kv_n_heads: int
    head_dim: int
    n_layers: int
    vocab_size: int
    capacity: int
    moe_num_experts: int
    moe_top_k: int
    moe_normalize_expert_weights: float | None
    clip_qkv: float | None
    rope_theta: float
    eos_token_ids: tuple[int, ...]
    precision: str = "bf16"

    @property
    def qkv_width(self) -> int:
        return self.d_model + 2 * self.kv_n_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_n_heads * self.head_dim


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


def _float(value: object, label: str, lo: float, hi: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{label} must be finite and in [{lo}, {hi}]")
    return float(value)


def _subconfig(raw: dict, name: str) -> dict:
    if name not in raw:
        return {}
    value = raw[name]
    if not isinstance(value, dict):
        raise ValueError(f"DBRX {name} must be a JSON object")
    return value


def _parse_eos_ids(value: object, vocab_size: int, label: str) -> tuple[int, ...]:
    if type(value) is int:
        return (_integer(value, label, 0, vocab_size - 1),)
    if isinstance(value, list) and 1 <= len(value) <= MAX_EOS_IDS:
        ids = []
        seen = set()
        for item in value:
            token_id = _integer(item, label, 0, vocab_size - 1)
            if token_id in seen:
                raise ValueError(f"DBRX {label} contains duplicate token ID {token_id}")
            seen.add(token_id)
            ids.append(token_id)
        return tuple(ids)
    raise ValueError(
        f"DBRX {label} must be an integer or a list of 1..{MAX_EOS_IDS} unique integers"
    )


def _resolve_rope_theta(raw: dict, attn: dict) -> float:
    if "rope_scaling" in raw and "rope_parameters" in raw:
        raise ValueError("DBRX cannot specify both rope_scaling and rope_parameters")
    attn_theta = attn.get("rope_theta") if "rope_theta" in attn else None
    if "rope_theta" in attn and attn_theta is None:
        raise ValueError("DBRX attn_config.rope_theta cannot be null")
    top_theta = raw.get("rope_theta") if "rope_theta" in raw else None
    if "rope_theta" in raw and top_theta is None:
        raise ValueError("DBRX rope_theta cannot be null")

    rope_param_theta = None
    for field in ("rope_scaling", "rope_parameters"):
        if field not in raw:
            continue
        rope = raw[field]
        if (
            not isinstance(rope, dict)
            or rope.get("rope_type") != "default"
            or rope.keys() - {"rope_type", "rope_theta"}
        ):
            raise ValueError("DBRX supports only default RoPE")
        if "rope_theta" in rope:
            if rope["rope_theta"] is None:
                raise ValueError(f"DBRX {field}.rope_theta cannot be null")
            rope_param_theta = rope["rope_theta"]

    explicit = [
        _float(val, label, 1.0, float(1 << 32))
        for label, val in (
            ("attn_config.rope_theta", attn_theta),
            ("rope_theta", top_theta),
            ("rope_parameters.rope_theta", rope_param_theta),
        )
        if val is not None
    ]
    if explicit:
        first = explicit[0]
        if any(other != first for other in explicit[1:]):
            raise ValueError("DBRX rope_theta values disagree across config sections")
        return first
    return 10000.0


def _resolve_eos(
    raw: dict,
    vocab_size: int,
    generation_config: dict | None,
    tokenizer_eos_id: int | Callable[[], int | None] | None,
) -> tuple[int, ...]:
    if generation_config is not None and "eos_token_id" in generation_config:
        if generation_config["eos_token_id"] is None:
            raise ValueError("DBRX generation_config.json eos_token_id cannot be null")
        return _parse_eos_ids(
            generation_config["eos_token_id"], vocab_size, "generation_config.eos_token_id"
        )
    if "eos_token_id" in raw:
        if raw["eos_token_id"] is None:
            raise ValueError("DBRX config.json eos_token_id cannot be null")
        return _parse_eos_ids(raw["eos_token_id"], vocab_size, "eos_token_id")
    resolved_eos = tokenizer_eos_id() if callable(tokenizer_eos_id) else tokenizer_eos_id
    if resolved_eos is not None:
        return (_integer(resolved_eos, "tokenizer eos_token_id", 0, vocab_size - 1),)
    raise ValueError(
        "DBRX requires eos_token_id in generation_config.json, config.json, or tokenizer"
    )


def read_config(
    raw: dict,
    requested_capacity: int | None,
    *,
    precision: str = "bf16",
    generation_config: dict | None = None,
    tokenizer_eos_id: int | Callable[[], int | None] | None = None,
) -> Config:
    if precision not in ("bf16", "fp32"):
        raise ValueError("DBRX supports only bf16 and fp32 precision")
    if raw.get("model_type") != "dbrx" or raw.get("architectures") != ["DbrxForCausalLM"]:
        raise ValueError("Expected a DbrxForCausalLM checkpoint")
    if "quantization_config" in raw and raw["quantization_config"] is not None:
        raise ValueError("DBRX requires an unquantized checkpoint")
    tie = raw.get("tie_word_embeddings", False)
    if type(tie) is not bool or tie:
        raise ValueError("DBRX requires tie_word_embeddings=False")

    d_model = _integer(raw.get("d_model", 2048), "d_model", 2, 32768)
    n_heads = _integer(raw.get("n_heads", 16), "n_heads", 1, 256)
    if d_model % n_heads != 0:
        raise ValueError("DBRX requires d_model to be divisible by n_heads")
    head_dim = d_model // n_heads
    if head_dim < 2 or head_dim > 256 or head_dim % 2 != 0:
        raise ValueError("DBRX requires an even head_dim in [2, 256]")
    n_layers = _integer(raw.get("n_layers", 24), "n_layers", 1, 128)
    vocab_size = _integer(raw.get("vocab_size", 32000), "vocab_size", 1, 262144)
    max_seq_len = _integer(raw.get("max_seq_len", 2048), "max_seq_len", 2, INT32_MAX)

    maximum = min(MAX_CAPACITY, max_seq_len)
    capacity = (
        maximum
        if requested_capacity is None
        else _integer(requested_capacity, "max_sequence_length", 2, maximum)
    )

    attn = _subconfig(raw, "attn_config")
    kv_n_heads = _integer(attn.get("kv_n_heads", 1), "attn_config.kv_n_heads", 1, n_heads)
    if n_heads % kv_n_heads != 0:
        raise ValueError("DBRX requires n_heads to be divisible by attn_config.kv_n_heads")
    raw_clip = attn.get("clip_qkv", None)
    clip_upper = BFLOAT16_MAX if precision == "bf16" else FLOAT32_MAX
    clip_qkv = (
        None
        if raw_clip is None
        else _float(raw_clip, "attn_config.clip_qkv", 2.0**-126, clip_upper)
    )
    rope_theta = _resolve_rope_theta(raw, attn)
    if not math.isfinite((capacity - 1) * (1.0 / (rope_theta**0.0))):
        raise ValueError("DBRX RoPE angle overflows at the configured capacity")

    ffn = _subconfig(raw, "ffn_config")
    if "hidden_size" in ffn:
        if ffn["hidden_size"] is None:
            raise ValueError("DBRX ffn_config.hidden_size cannot be null")
        ffn_d_model = _integer(ffn["hidden_size"], "ffn_config.hidden_size", 2, 32768)
        if ffn_d_model != d_model:
            raise ValueError("DBRX ffn_config.hidden_size must match d_model")
    act_fn = ffn.get("ffn_act_fn", {"name": "silu"}) if "ffn_act_fn" in ffn else {"name": "silu"}
    if not isinstance(act_fn, dict) or act_fn != {"name": "silu"}:
        raise ValueError("DBRX supports only ffn_act_fn={'name': 'silu'}")
    ffn_hidden_size = _integer(
        ffn.get("ffn_hidden_size", 3584), "ffn_config.ffn_hidden_size", 1, 131072
    )
    moe_num_experts = _integer(ffn.get("moe_num_experts", 4), "ffn_config.moe_num_experts", 1, 256)
    moe_top_k = _integer(ffn.get("moe_top_k", 1), "ffn_config.moe_top_k", 1, moe_num_experts)

    if "moe_normalize_expert_weights" in ffn:
        raw_norm = ffn["moe_normalize_expert_weights"]
    else:
        raw_norm = 1.0
    if raw_norm is None:
        moe_norm = None
    else:
        moe_norm = _float(raw_norm, "ffn_config.moe_normalize_expert_weights", 1.0, 1.0)

    eos_token_ids = _resolve_eos(raw, vocab_size, generation_config, tokenizer_eos_id)

    return Config(
        d_model=d_model,
        ffn_hidden_size=ffn_hidden_size,
        n_heads=n_heads,
        kv_n_heads=kv_n_heads,
        head_dim=head_dim,
        n_layers=n_layers,
        vocab_size=vocab_size,
        capacity=capacity,
        moe_num_experts=moe_num_experts,
        moe_top_k=moe_top_k,
        moe_normalize_expert_weights=moe_norm,
        clip_qkv=clip_qkv,
        rope_theta=rope_theta,
        eos_token_ids=eos_token_ids,
        precision=precision,
    )


def tensor_shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    expert_rows = cfg.moe_num_experts * cfg.ffn_hidden_size
    shapes: dict[str, tuple[int, ...]] = {
        "transformer.wte.weight": (cfg.vocab_size, cfg.d_model),
        "transformer.norm_f.weight": (cfg.d_model,),
        "lm_head.weight": (cfg.vocab_size, cfg.d_model),
    }
    layer_shapes = {
        "norm_attn_norm.norm_1.weight": (cfg.d_model,),
        "norm_attn_norm.norm_2.weight": (cfg.d_model,),
        "norm_attn_norm.attn.Wqkv.weight": (cfg.qkv_width, cfg.d_model),
        "norm_attn_norm.attn.out_proj.weight": (cfg.d_model, cfg.d_model),
        "ffn.router.layer.weight": (cfg.moe_num_experts, cfg.d_model),
        "ffn.experts.mlp.w1": (expert_rows, cfg.d_model),
        "ffn.experts.mlp.v1": (expert_rows, cfg.d_model),
        "ffn.experts.mlp.w2": (expert_rows, cfg.d_model),
    }
    for layer in range(cfg.n_layers):
        shapes.update(
            {f"transformer.blocks.{layer}.{key}": shape for key, shape in layer_shapes.items()}
        )
    return shapes
