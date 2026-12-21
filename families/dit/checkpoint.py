# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration, label-map, scheduler, and PyTorch weight loader for DiT."""

from __future__ import annotations

import io
import json
import math
import os
import pickletools
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

VAE_SCALE_PER_BLOCK = 2
DIT_NUM_CLASSES = 1000
MAX_IMAGE_SIZE = 1024
MAX_LATENT_SIZE = 128
MAX_PATCH_TOKENS = 4096
MAX_VAE_TOKENS = 16_384
MAX_ACTIVATION_ELEMENTS = 64 * 1024 * 1024
MAX_ATTN_SCORE_ELEMENTS = 64 * 1024 * 1024
MAX_LATENT_CHANNELS = 64
MAX_TRAIN_TIMESTEPS = 100_000
MAX_LAYERS = 256
MAX_HEADS = 256
MAX_HEAD_DIM = 1024
MAX_INNER_DIM = 4096
MAX_VAE_BLOCKS = 8
MAX_VAE_BLOCK_CHANNELS = 2048
MAX_VAE_LAYERS_PER_BLOCK = 16
MAX_PROMPT_BYTES = 4096
MAX_CONFIG_JSON_BYTES = 4 * 1024 * 1024
MAX_RUNTIME_JSON_BYTES = 8 * 1024 * 1024
MAX_TRANSFORMER_PLAN_BYTES = 8 * (1024**3)
MAX_VAE_PLAN_BYTES = 2 * (1024**3)
MAX_CHECKPOINT_BYTES = 16 * (1024**3)
MAX_ZIP_CD_BYTES = 16 * 1024 * 1024
MAX_ZIP_ENTRIES = 8192
MAX_PICKLE_HEADER_BYTES = 16 * 1024 * 1024
MAX_TRANSFORMER_PARAMS = 2_000_000_000
MAX_VAE_DECODER_PARAMS = 500_000_000
MIN_FP32_NORMAL = float(np.finfo(np.float32).tiny)
MAX_FP32_FINITE = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class TransformerConfig:
    num_attention_heads: int
    attention_head_dim: int
    in_channels: int
    out_channels: int
    num_layers: int
    attention_bias: bool
    sample_size: int
    patch_size: int
    activation_fn: str
    num_embeds_ada_norm: int
    norm_eps: float

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def grid_size(self) -> int:
        return self.sample_size // self.patch_size


@dataclass(frozen=True)
class VaeConfig:
    in_channels: int
    out_channels: int
    latent_channels: int
    block_out_channels: tuple[int, ...]
    layers_per_block: int
    norm_num_groups: int
    sample_size: int
    scaling_factor: float
    use_post_quant_conv: bool
    mid_block_add_attention: bool

    @property
    def spatial_scale_factor(self) -> int:
        return VAE_SCALE_PER_BLOCK ** (len(self.block_out_channels) - 1)


@dataclass(frozen=True)
class SchedulerConfig:
    num_train_timesteps: int
    beta_start: float
    beta_end: float
    beta_schedule: str
    clip_sample: bool
    clip_sample_range: float
    set_alpha_to_one: bool
    steps_offset: int
    prediction_type: str
    timestep_spacing: str
    rescale_betas_zero_snr: bool
    alphas_cumprod: tuple[float, ...]


@dataclass(frozen=True)
class SnapshotMetadata:
    transformer: TransformerConfig
    vae: VaeConfig
    scheduler: SchedulerConfig
    label_to_id: dict[str, int]
    image_size: int


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON configuration key {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON literal {token!r} is not allowed")


def _parse_finite_json_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"JSON float literal {token!r} overflowed to non-finite")
    return val


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing required configuration file: {path}")
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size <= 0 or size > MAX_CONFIG_JSON_BYTES:
            raise ValueError(
                f"{path.name}: JSON file size {size} outside (0, {MAX_CONFIG_JSON_BYTES}]"
            )
        raw_bytes = handle.read(MAX_CONFIG_JSON_BYTES + 1)
    if len(raw_bytes) > MAX_CONFIG_JSON_BYTES:
        raise ValueError(f"{path.name}: JSON file exceeds {MAX_CONFIG_JSON_BYTES} bytes")
    raw = raw_bytes.decode("utf-8")
    if "\x00" in raw:
        raise ValueError(f"{path.name}: raw NUL bytes are not allowed")
    data = json.loads(
        raw,
        object_pairs_hook=_unique_keys,
        parse_constant=_reject_nonfinite_json_constant,
        parse_float=_parse_finite_json_float,
    )
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: top-level JSON value must be an object")
    return data


def _opt_int(
    data: dict[str, Any],
    key: str,
    default: int,
    *,
    minimum: int = 0,
    maximum: int = 2_147_483_647,
) -> int:
    value = data[key] if key in data else default
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer, got {value!r}")
    if value < minimum or value > maximum:
        raise ValueError(f"{key}={value} is outside [{minimum}, {maximum}]")
    return value


def _req_int(
    data: dict[str, Any],
    key: str,
    *,
    minimum: int = 0,
    maximum: int = 2_147_483_647,
) -> int:
    if key not in data:
        raise ValueError(f"missing required integer field {key!r}")
    value = data[key]
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer, got {value!r}")
    if value < minimum or value > maximum:
        raise ValueError(f"{key}={value} is outside [{minimum}, {maximum}]")
    return value


def _opt_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    value = data[key] if key in data else default
    if type(value) is not bool:
        raise ValueError(f"{key} must be a boolean, got {value!r}")
    return value


def _opt_float(
    data: dict[str, Any],
    key: str,
    default: float,
    *,
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
) -> float:
    raw = data[key] if key in data else default
    if type(raw) not in (int, float):
        raise ValueError(f"{key} must be a finite number, got {raw!r}")
    if type(raw) is int and abs(raw) > int(MAX_FP32_FINITE):
        raise ValueError(f"{key} integer out of float32 range: {raw!r}")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite, got {raw!r}")
    if gt is not None and not (value > gt):
        raise ValueError(f"{key}={value} must be > {gt}")
    if ge is not None and not (value >= ge):
        raise ValueError(f"{key}={value} must be >= {ge}")
    if lt is not None and not (value < lt):
        raise ValueError(f"{key}={value} must be < {lt}")
    return value


def _opt_str(data: dict[str, Any], key: str, default: str) -> str:
    value = data[key] if key in data else default
    if type(value) is not str or not value:
        raise ValueError(f"{key} must be a non-empty string, got {value!r}")
    return value


def _canonical_nonneg_int_key(key: str) -> int:
    if not key or not key.isascii() or not key.isdigit():
        raise ValueError(f"id2label key {key!r} must be a canonical non-negative decimal integer")
    if len(key) > 1 and key.startswith("0"):
        raise ValueError(f"id2label key {key!r} must not have leading zeros")
    return int(key)


def _parse_label_map(model_index: dict[str, Any], num_classes: int) -> dict[str, int]:
    if "id2label" not in model_index or not isinstance(model_index["id2label"], dict):
        raise ValueError("model_index.json must contain an object 'id2label'")
    id2label = model_index["id2label"]
    if len(id2label) != num_classes:
        raise ValueError(
            f"id2label entry count ({len(id2label)}) must match num_embeds_ada_norm ({num_classes})"
        )
    seen_ids: set[int] = set()
    labels: dict[str, int] = {}
    for raw_key, raw_value in id2label.items():
        class_id = _canonical_nonneg_int_key(raw_key)
        if class_id < 0 or class_id >= num_classes:
            raise ValueError(f"id2label class id {class_id} out of range [0, {num_classes - 1}]")
        if class_id in seen_ids:
            raise ValueError(f"duplicate class id {class_id} in id2label")
        seen_ids.add(class_id)
        if type(raw_value) is not str or not raw_value.strip():
            raise ValueError(f"id2label[{raw_key!r}] must be a non-empty string")
        for item in raw_value.split(","):
            stripped = item.lstrip().rstrip()
            if not stripped:
                raise ValueError(f"id2label[{raw_key!r}] contains an empty comma-separated alias")
            if "\x00" in stripped:
                raise ValueError(f"id2label[{raw_key!r}] alias must not contain NUL characters")
            if len(stripped.encode("utf-8")) > MAX_PROMPT_BYTES:
                raise ValueError(f"id2label[{raw_key!r}] alias exceeds {MAX_PROMPT_BYTES} bytes")
            if (
                stripped.isascii()
                and stripped.isdigit()
                and (len(stripped) == 1 or not stripped.startswith("0"))
            ):
                numeric_alias = int(stripped)
                if 0 <= numeric_alias < num_classes and numeric_alias != class_id:
                    raise ValueError(
                        f"id2label[{raw_key!r}] numeric alias {stripped!r} conflicts with class ID {numeric_alias}"
                    )
            labels[stripped] = class_id
    return dict(sorted(labels.items()))


def _parse_transformer_config(
    data: dict[str, Any], *, index_class_name: str = "DiTTransformer2DModel"
) -> TransformerConfig:
    cls_name = _opt_str(data, "_class_name", "DiTTransformer2DModel")
    if cls_name not in ("Transformer2DModel", "DiTTransformer2DModel"):
        raise ValueError(f"unsupported DiT transformer _class_name {cls_name!r}")

    heads = _opt_int(data, "num_attention_heads", 16, minimum=1, maximum=MAX_HEADS)
    head_dim = _opt_int(data, "attention_head_dim", 72, minimum=1, maximum=MAX_HEAD_DIM)
    inner_dim = heads * head_dim
    if inner_dim > MAX_INNER_DIM:
        raise ValueError(f"inner_dim ({inner_dim}) exceeds maximum {MAX_INNER_DIM}")
    if inner_dim % 4 != 0:
        raise ValueError(f"inner_dim ({inner_dim}) must be divisible by 4 for 2D sincos embeddings")

    in_channels = _opt_int(data, "in_channels", 4, minimum=1, maximum=MAX_LATENT_CHANNELS)
    # Diffusers DiTPipeline evaluates transformer.config.out_channels // 2 unconditionally,
    # so omitted or null out_channels fails in the reference pipeline and must be rejected.
    out_channels = _req_int(data, "out_channels", minimum=1, maximum=2 * MAX_LATENT_CHANNELS)
    if out_channels not in (in_channels, 2 * in_channels):
        raise ValueError(
            f"out_channels ({out_channels}) must equal in_channels ({in_channels}) "
            f"or 2 * in_channels ({2 * in_channels})"
        )

    num_layers = _opt_int(data, "num_layers", 28, minimum=1, maximum=MAX_LAYERS)
    _opt_float(data, "dropout", 0.0, ge=0.0, lt=1.0)
    _opt_int(data, "norm_num_groups", 32, minimum=1, maximum=MAX_INNER_DIM)
    attention_bias = _opt_bool(data, "attention_bias", True)
    sample_size = _opt_int(data, "sample_size", 32, minimum=1, maximum=MAX_LATENT_SIZE)
    patch_size = _opt_int(data, "patch_size", 2, minimum=1, maximum=MAX_LATENT_SIZE)
    if sample_size % patch_size != 0:
        raise ValueError(
            f"sample_size ({sample_size}) must be divisible by patch_size ({patch_size})"
        )
    grid = sample_size // patch_size
    if grid * grid > MAX_PATCH_TOKENS:
        raise ValueError(f"patch token count ({grid * grid}) exceeds maximum {MAX_PATCH_TOKENS}")
    if patch_size * patch_size * out_channels > 65_536:
        raise ValueError(
            f"patch projection rows ({patch_size * patch_size * out_channels}) exceed maximum 65536"
        )

    activation_fn = _opt_str(data, "activation_fn", "gelu-approximate")
    if activation_fn not in ("gelu-approximate", "gelu"):
        raise ValueError(f"unsupported DiT activation_fn {activation_fn!r}")

    if "num_embeds_ada_norm" in data and data["num_embeds_ada_norm"] is None:
        raise ValueError("num_embeds_ada_norm cannot be null for ada_norm_zero")
    # Diffusers DiTPipeline hardcodes unconditional class label 1000 for CFG.
    raw_num_classes = data.get("num_embeds_ada_norm", DIT_NUM_CLASSES)
    if type(raw_num_classes) is not int or raw_num_classes != DIT_NUM_CLASSES:
        raise ValueError(
            f"DiTPipeline requires integer num_embeds_ada_norm={DIT_NUM_CLASSES}, got {raw_num_classes!r}"
        )
    num_embeds_ada_norm = DIT_NUM_CLASSES
    _opt_bool(data, "upcast_attention", False)

    # Legacy Transformer2DModel loader selected by model_index.json requires an explicit
    # norm_type='ada_norm_zero' in Diffusers so modeling_utils remaps it to DiTTransformer2DModel.
    if index_class_name == "Transformer2DModel" and "norm_type" not in data:
        raise ValueError("legacy Transformer2DModel requires explicit norm_type='ada_norm_zero'")
    norm_type = _opt_str(data, "norm_type", "ada_norm_zero")
    if norm_type != "ada_norm_zero":
        raise ValueError(f"DiT requires norm_type='ada_norm_zero', got {norm_type!r}")

    norm_elementwise_affine = _opt_bool(data, "norm_elementwise_affine", False)
    if norm_elementwise_affine:
        raise ValueError("DiT requires norm_elementwise_affine=False")

    norm_eps = _opt_float(data, "norm_eps", 1e-5, ge=MIN_FP32_NORMAL, lt=1.0)
    norm_eps_f32 = float(np.float32(norm_eps))
    if not math.isfinite(norm_eps_f32) or norm_eps_f32 < MIN_FP32_NORMAL:
        raise ValueError(f"norm_eps={norm_eps} underflows normal float32")

    for nullable_key in ("cross_attention_dim", "num_vector_embeds"):
        if nullable_key in data and data[nullable_key] is not None:
            raise ValueError(f"DiT requires {nullable_key}=null, got {data[nullable_key]!r}")
    for false_key in ("only_cross_attention", "use_linear_projection"):
        if _opt_bool(data, false_key, False):
            raise ValueError(f"DiT requires {false_key}=False")

    return TransformerConfig(
        num_attention_heads=heads,
        attention_head_dim=head_dim,
        in_channels=in_channels,
        out_channels=out_channels,
        num_layers=num_layers,
        attention_bias=attention_bias,
        sample_size=sample_size,
        patch_size=patch_size,
        activation_fn=activation_fn,
        num_embeds_ada_norm=num_embeds_ada_norm,
        norm_eps=norm_eps_f32,
    )


def _parse_vae_config(data: dict[str, Any]) -> VaeConfig:
    cls_name = _opt_str(data, "_class_name", "AutoencoderKL")
    if cls_name != "AutoencoderKL":
        raise ValueError(f"unsupported VAE _class_name {cls_name!r}")

    act_fn = _opt_str(data, "act_fn", "silu")
    if act_fn != "silu":
        raise ValueError(f"DiT VAE requires act_fn='silu', got {act_fn!r}")

    in_channels = _opt_int(data, "in_channels", 3, minimum=1, maximum=MAX_LATENT_CHANNELS)
    out_channels = _opt_int(data, "out_channels", 3, minimum=1, maximum=3)
    if out_channels != 3:
        raise ValueError(f"DiT VAE must output 3 RGB channels, got {out_channels}")
    latent_channels = _opt_int(data, "latent_channels", 4, minimum=1, maximum=MAX_LATENT_CHANNELS)

    raw_blocks = data["block_out_channels"] if "block_out_channels" in data else [64]
    if not isinstance(raw_blocks, list) or not (1 <= len(raw_blocks) <= MAX_VAE_BLOCKS):
        raise ValueError(
            f"vae block_out_channels must be a list of 1..{MAX_VAE_BLOCKS} positive integers"
        )
    block_out_channels = []
    for item in raw_blocks:
        if type(item) is not int or not (1 <= item <= MAX_VAE_BLOCK_CHANNELS):
            raise ValueError(f"invalid vae block_out_channels entry {item!r}")
        block_out_channels.append(item)

    norm_num_groups = _opt_int(
        data, "norm_num_groups", 32, minimum=1, maximum=MAX_VAE_BLOCK_CHANNELS
    )
    for ch in block_out_channels:
        if ch % norm_num_groups != 0:
            raise ValueError(
                f"vae block channel {ch} is not divisible by norm_num_groups {norm_num_groups}"
            )

    # Match AutoencoderKL.__init__ defaults for both encoder and decoder block lists.
    raw_down = data["down_block_types"] if "down_block_types" in data else ["DownEncoderBlock2D"]
    if raw_down != ["DownEncoderBlock2D"] * len(block_out_channels):
        raise ValueError(
            f"vae down_block_types ({raw_down!r}) must have one 'DownEncoderBlock2D' per block_out_channels entry"
        )
    raw_up = data["up_block_types"] if "up_block_types" in data else ["UpDecoderBlock2D"]
    if raw_up != ["UpDecoderBlock2D"] * len(block_out_channels):
        raise ValueError(
            f"vae up_block_types ({raw_up!r}) must have one 'UpDecoderBlock2D' per block_out_channels entry"
        )

    layers_per_block = _opt_int(
        data, "layers_per_block", 1, minimum=1, maximum=MAX_VAE_LAYERS_PER_BLOCK
    )
    sample_size = _opt_int(data, "sample_size", 32, minimum=1, maximum=MAX_IMAGE_SIZE)
    min_safe_scale = 1.0 / MAX_FP32_FINITE
    max_safe_scale = 1.0 / MIN_FP32_NORMAL
    scaling_factor = _opt_float(
        data, "scaling_factor", 0.18215, gt=min_safe_scale, lt=max_safe_scale
    )
    inv_scale_f64 = 1.0 / scaling_factor
    if (
        not math.isfinite(inv_scale_f64)
        or inv_scale_f64 < MIN_FP32_NORMAL
        or inv_scale_f64 > MAX_FP32_FINITE
    ):
        raise ValueError(f"vae scaling_factor={scaling_factor} has out-of-range FP32 reciprocal")
    inv_scale_f32 = float(np.float32(inv_scale_f64))
    if not math.isfinite(inv_scale_f32) or inv_scale_f32 < MIN_FP32_NORMAL:
        raise ValueError(
            f"vae scaling_factor={scaling_factor} has non-finite or zero FP32 reciprocal"
        )

    use_post_quant_conv = _opt_bool(data, "use_post_quant_conv", True)
    mid_block_add_attention = _opt_bool(data, "mid_block_add_attention", True)

    for unsupported_opt in ("shift_factor", "latents_mean", "latents_std"):
        if unsupported_opt in data and data[unsupported_opt] is not None:
            raise ValueError(f"DiT VAE requires {unsupported_opt}=null")

    return VaeConfig(
        in_channels=in_channels,
        out_channels=out_channels,
        latent_channels=latent_channels,
        block_out_channels=tuple(block_out_channels),
        layers_per_block=layers_per_block,
        norm_num_groups=norm_num_groups,
        sample_size=sample_size,
        scaling_factor=scaling_factor,
        use_post_quant_conv=use_post_quant_conv,
        mid_block_add_attention=mid_block_add_attention,
    )


def _compute_alphas_cumprod(
    num_train_timesteps: int,
    beta_start: float,
    beta_end: float,
    beta_schedule: str,
    trained_betas: list[float] | None,
    rescale_betas_zero_snr: bool,
) -> tuple[float, ...]:
    if trained_betas is not None:
        if len(trained_betas) != num_train_timesteps:
            raise ValueError("trained_betas length must equal num_train_timesteps")
        betas = np.asarray(trained_betas, dtype=np.float32)
    elif beta_schedule == "linear":
        betas = np.linspace(beta_start, beta_end, num_train_timesteps, dtype=np.float32)
    elif beta_schedule == "scaled_linear":
        betas = (
            np.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps, dtype=np.float32) ** 2
        )
    elif beta_schedule == "squaredcos_cap_v2":
        values = []
        for idx in range(num_train_timesteps):
            t1 = idx / num_train_timesteps
            t2 = (idx + 1) / num_train_timesteps
            a1 = math.cos((t1 + 0.008) / 1.008 * math.pi / 2.0) ** 2
            a2 = math.cos((t2 + 0.008) / 1.008 * math.pi / 2.0) ** 2
            values.append(min(1.0 - a2 / a1, 0.999))
        betas = np.asarray(values, dtype=np.float32)
    else:
        raise ValueError(f"unsupported DDIM beta_schedule {beta_schedule!r}")

    if not np.isfinite(betas).all() or np.any(betas <= 0.0) or np.any(betas >= 1.0):
        raise ValueError("DDIM betas must lie strictly in (0, 1)")

    if rescale_betas_zero_snr:
        alphas = (1.0 - betas).astype(np.float32)
        alphas_bar_sqrt = np.sqrt(np.cumprod(alphas.astype(np.float64), dtype=np.float64))
        s0 = float(alphas_bar_sqrt[0])
        sT = float(alphas_bar_sqrt[-1])
        if s0 == sT:
            raise ValueError("degenerate beta schedule for zero-SNR rescaling")
        alphas_bar_sqrt = (alphas_bar_sqrt - sT) * (s0 / (s0 - sT))
        alphas_cumprod = (alphas_bar_sqrt**2).astype(np.float32)
    else:
        alphas = (1.0 - betas).astype(np.float32)
        # Match PyTorch CPU torch.cumprod(float32), which accumulates in float64 before narrowing.
        alphas_cumprod = np.cumprod(alphas.astype(np.float64), dtype=np.float64).astype(np.float32)

    if (
        not np.isfinite(alphas_cumprod).all()
        or np.any(alphas_cumprod < MIN_FP32_NORMAL)
        or np.any(alphas_cumprod >= 1.0)
    ):
        raise ValueError("DDIM alphas_cumprod must lie in [float32.tiny, 1)")
    if np.any(np.diff(alphas_cumprod) > 0.0):
        raise ValueError("DDIM alphas_cumprod must be non-increasing")
    return tuple(float(v) for v in alphas_cumprod)


def _parse_scheduler_config(data: dict[str, Any]) -> SchedulerConfig:
    cls_name = _opt_str(data, "_class_name", "DDIMScheduler")
    if cls_name != "DDIMScheduler":
        raise ValueError(f"DiT requires scheduler _class_name='DDIMScheduler', got {cls_name!r}")

    num_train_timesteps = _opt_int(
        data, "num_train_timesteps", 1000, minimum=1, maximum=MAX_TRAIN_TIMESTEPS
    )
    beta_start = _opt_float(data, "beta_start", 0.0001, gt=0.0, lt=1.0)
    beta_end = _opt_float(data, "beta_end", 0.02, gt=0.0, lt=1.0)
    beta_schedule = _opt_str(data, "beta_schedule", "linear")

    trained_betas: list[float] | None = None
    if "trained_betas" in data and data["trained_betas"] is not None:
        raw_tb = data["trained_betas"]
        if not isinstance(raw_tb, list) or len(raw_tb) != num_train_timesteps:
            raise ValueError("trained_betas must be null or a float list of num_train_timesteps")
        trained_betas = []
        for item in raw_tb:
            if type(item) not in (int, float):
                raise ValueError(f"invalid trained_betas entry {item!r}")
            if type(item) is int and (item <= 0 or item >= 1):
                raise ValueError(f"trained_betas entry {item!r} must lie strictly in (0, 1)")
            val = float(item)
            if not math.isfinite(val) or not (0.0 < val < 1.0):
                raise ValueError(f"trained_betas entry {item!r} must lie strictly in (0, 1)")
            trained_betas.append(val)

    clip_sample = _opt_bool(data, "clip_sample", True)
    clip_sample_range = _opt_float(
        data, "clip_sample_range", 1.0, ge=MIN_FP32_NORMAL, lt=MAX_FP32_FINITE
    )
    clip_range_f32 = float(np.float32(clip_sample_range))
    if not math.isfinite(clip_range_f32) or clip_range_f32 < MIN_FP32_NORMAL:
        raise ValueError(f"clip_sample_range={clip_sample_range} is not normal positive float32")
    set_alpha_to_one = _opt_bool(data, "set_alpha_to_one", True)
    steps_offset = _opt_int(data, "steps_offset", 0, minimum=0, maximum=num_train_timesteps - 1)

    prediction_type = _opt_str(data, "prediction_type", "epsilon")
    if prediction_type not in ("epsilon", "sample", "v_prediction"):
        raise ValueError(f"unsupported prediction_type {prediction_type!r}")

    if _opt_bool(data, "thresholding", False):
        raise ValueError("dynamic thresholding is not supported for latent DiT")

    timestep_spacing = _opt_str(data, "timestep_spacing", "leading")
    if timestep_spacing != "leading":
        raise ValueError(f"DiT requires DDIM timestep_spacing='leading', got {timestep_spacing!r}")

    rescale_betas_zero_snr = _opt_bool(data, "rescale_betas_zero_snr", False)
    if rescale_betas_zero_snr:
        raise ValueError("DiT does not support rescale_betas_zero_snr=True")

    alphas_cumprod = _compute_alphas_cumprod(
        num_train_timesteps,
        beta_start,
        beta_end,
        beta_schedule,
        trained_betas,
        rescale_betas_zero_snr,
    )
    return SchedulerConfig(
        num_train_timesteps=num_train_timesteps,
        beta_start=beta_start,
        beta_end=beta_end,
        beta_schedule=beta_schedule,
        clip_sample=clip_sample,
        clip_sample_range=clip_sample_range,
        set_alpha_to_one=set_alpha_to_one,
        steps_offset=steps_offset,
        prediction_type=prediction_type,
        timestep_spacing=timestep_spacing,
        rescale_betas_zero_snr=rescale_betas_zero_snr,
        alphas_cumprod=alphas_cumprod,
    )


def validate_snapshot(root: Path) -> SnapshotMetadata:
    model_index = _load_json(root / "model_index.json")
    if model_index.get("_class_name") != "DiTPipeline":
        raise ValueError(
            f"model_index.json: expected _class_name='DiTPipeline', got {model_index.get('_class_name')!r}"
        )
    if model_index.get("scheduler") != ["diffusers", "DDIMScheduler"]:
        raise ValueError(
            f"model_index.json: expected DDIMScheduler, got {model_index.get('scheduler')!r}"
        )
    if model_index.get("transformer") not in (
        ["diffusers", "Transformer2DModel"],
        ["diffusers", "DiTTransformer2DModel"],
    ):
        raise ValueError(
            f"model_index.json: unsupported transformer entry {model_index.get('transformer')!r}"
        )
    if model_index.get("vae") != ["diffusers", "AutoencoderKL"]:
        raise ValueError(
            f"model_index.json: expected AutoencoderKL, got {model_index.get('vae')!r}"
        )

    transformer = _parse_transformer_config(
        _load_json(root / "transformer" / "config.json"),
        index_class_name=str(model_index["transformer"][1]),
    )
    vae = _parse_vae_config(_load_json(root / "vae" / "config.json"))
    scheduler = _parse_scheduler_config(_load_json(root / "scheduler" / "scheduler_config.json"))

    if transformer.in_channels != vae.latent_channels:
        raise ValueError(
            f"transformer in_channels ({transformer.in_channels}) != "
            f"vae latent_channels ({vae.latent_channels})"
        )

    patch_tokens = transformer.grid_size * transformer.grid_size
    if transformer.num_attention_heads * patch_tokens * patch_tokens > MAX_ATTN_SCORE_ELEMENTS:
        raise ValueError("transformer attention score matrix exceeds maximum element budget")
    if 4 * transformer.inner_dim * patch_tokens > MAX_ACTIVATION_ELEMENTS:
        raise ValueError("transformer MLP activation exceeds maximum element budget")

    mid_tokens = transformer.sample_size * transformer.sample_size
    if mid_tokens > MAX_VAE_TOKENS or (
        vae.mid_block_add_attention and mid_tokens * mid_tokens > MAX_ATTN_SCORE_ELEMENTS
    ):
        raise ValueError(f"VAE mid-block spatial token count ({mid_tokens}) exceeds budget")

    rev_vae_channels = list(reversed(vae.block_out_channels))
    spatial = transformer.sample_size
    for block_idx, out_c in enumerate(rev_vae_channels):
        if out_c * spatial * spatial > MAX_ACTIVATION_ELEMENTS:
            raise ValueError("VAE decoder feature map exceeds maximum activation element budget")
        if block_idx < len(rev_vae_channels) - 1:
            spatial *= VAE_SCALE_PER_BLOCK
            if out_c * spatial * spatial > MAX_ACTIVATION_ELEMENTS:
                raise ValueError(
                    "VAE upsampled feature map exceeds maximum activation element budget"
                )

    image_size = transformer.sample_size * vae.spatial_scale_factor
    if not (8 <= image_size <= MAX_IMAGE_SIZE):
        raise ValueError(f"derived image_size={image_size} is outside [8, {MAX_IMAGE_SIZE}]")

    t_param_total = sum(
        math.prod(shape) for shape in expected_transformer_shapes(transformer).values()
    )
    if t_param_total > MAX_TRANSFORMER_PARAMS:
        raise ValueError(
            f"transformer parameter count ({t_param_total}) exceeds {MAX_TRANSFORMER_PARAMS}"
        )
    v_param_total = sum(
        math.prod(shape)
        for shape in expected_vae_decoder_shapes(vae, legacy_mid_attention=True).values()
    )
    if v_param_total > MAX_VAE_DECODER_PARAMS:
        raise ValueError(
            f"vae decoder parameter count ({v_param_total}) exceeds {MAX_VAE_DECODER_PARAMS}"
        )
    label_to_id = _parse_label_map(model_index, transformer.num_embeds_ada_norm)

    for rel in (
        Path("transformer") / "diffusion_pytorch_model.bin",
        Path("vae") / "diffusion_pytorch_model.bin",
    ):
        if not (root / rel).is_file():
            raise FileNotFoundError(f"missing required weight file: {root / rel}")

    return SnapshotMetadata(
        transformer=transformer,
        vae=vae,
        scheduler=scheduler,
        label_to_id=label_to_id,
        image_size=image_size,
    )


def expected_transformer_shapes(cfg: TransformerConfig) -> dict[str, tuple[int, ...]]:
    dim = cfg.inner_dim
    ff_dim = 4 * dim
    p = cfg.patch_size
    shapes: dict[str, tuple[int, ...]] = {
        "pos_embed.proj.weight": (dim, cfg.in_channels, p, p),
        "pos_embed.proj.bias": (dim,),
        "proj_out_1.weight": (2 * dim, dim),
        "proj_out_1.bias": (2 * dim,),
        "proj_out_2.weight": (p * p * cfg.out_channels, dim),
        "proj_out_2.bias": (p * p * cfg.out_channels,),
    }
    for layer in range(cfg.num_layers):
        prefix = f"transformer_blocks.{layer}"
        for proj in ("to_q", "to_k", "to_v"):
            shapes[f"{prefix}.attn1.{proj}.weight"] = (dim, dim)
            if cfg.attention_bias:
                shapes[f"{prefix}.attn1.{proj}.bias"] = (dim,)
        shapes[f"{prefix}.attn1.to_out.0.weight"] = (dim, dim)
        shapes[f"{prefix}.attn1.to_out.0.bias"] = (dim,)
        shapes[f"{prefix}.ff.net.0.proj.weight"] = (ff_dim, dim)
        shapes[f"{prefix}.ff.net.0.proj.bias"] = (ff_dim,)
        shapes[f"{prefix}.ff.net.2.weight"] = (dim, ff_dim)
        shapes[f"{prefix}.ff.net.2.bias"] = (dim,)
        shapes[f"{prefix}.norm1.emb.timestep_embedder.linear_1.weight"] = (dim, 256)
        shapes[f"{prefix}.norm1.emb.timestep_embedder.linear_1.bias"] = (dim,)
        shapes[f"{prefix}.norm1.emb.timestep_embedder.linear_2.weight"] = (dim, dim)
        shapes[f"{prefix}.norm1.emb.timestep_embedder.linear_2.bias"] = (dim,)
        shapes[f"{prefix}.norm1.emb.class_embedder.embedding_table.weight"] = (
            cfg.num_embeds_ada_norm + 1,
            dim,
        )
        shapes[f"{prefix}.norm1.linear.weight"] = (6 * dim, dim)
        shapes[f"{prefix}.norm1.linear.bias"] = (6 * dim,)
    return shapes


def expected_vae_decoder_shapes(
    cfg: VaeConfig, *, legacy_mid_attention: bool
) -> dict[str, tuple[int, ...]]:
    rev_channels = list(reversed(cfg.block_out_channels))
    top = rev_channels[0]
    shapes: dict[str, tuple[int, ...]] = {}
    if cfg.use_post_quant_conv:
        shapes["post_quant_conv.weight"] = (cfg.latent_channels, cfg.latent_channels, 1, 1)
        shapes["post_quant_conv.bias"] = (cfg.latent_channels,)
    shapes["decoder.conv_in.weight"] = (top, cfg.latent_channels, 3, 3)
    shapes["decoder.conv_in.bias"] = (top,)
    for r in (0, 1):
        for norm in ("norm1", "norm2"):
            shapes[f"decoder.mid_block.resnets.{r}.{norm}.weight"] = (top,)
            shapes[f"decoder.mid_block.resnets.{r}.{norm}.bias"] = (top,)
        for conv in ("conv1", "conv2"):
            shapes[f"decoder.mid_block.resnets.{r}.{conv}.weight"] = (top, top, 3, 3)
            shapes[f"decoder.mid_block.resnets.{r}.{conv}.bias"] = (top,)
    if cfg.mid_block_add_attention:
        shapes["decoder.mid_block.attentions.0.group_norm.weight"] = (top,)
        shapes["decoder.mid_block.attentions.0.group_norm.bias"] = (top,)
        projs = (
            ("query", "key", "value", "proj_attn")
            if legacy_mid_attention
            else ("to_q", "to_k", "to_v", "to_out.0")
        )
        for proj in projs:
            shapes[f"decoder.mid_block.attentions.0.{proj}.weight"] = (top, top)
            shapes[f"decoder.mid_block.attentions.0.{proj}.bias"] = (top,)
    prev_c = top
    for block_idx, out_c in enumerate(rev_channels):
        for layer_idx in range(cfg.layers_per_block + 1):
            in_c = prev_c if layer_idx == 0 else out_c
            prefix = f"decoder.up_blocks.{block_idx}.resnets.{layer_idx}"
            shapes[f"{prefix}.norm1.weight"] = (in_c,)
            shapes[f"{prefix}.norm1.bias"] = (in_c,)
            shapes[f"{prefix}.conv1.weight"] = (out_c, in_c, 3, 3)
            shapes[f"{prefix}.conv1.bias"] = (out_c,)
            shapes[f"{prefix}.norm2.weight"] = (out_c,)
            shapes[f"{prefix}.norm2.bias"] = (out_c,)
            shapes[f"{prefix}.conv2.weight"] = (out_c, out_c, 3, 3)
            shapes[f"{prefix}.conv2.bias"] = (out_c,)
            if in_c != out_c:
                shapes[f"{prefix}.conv_shortcut.weight"] = (out_c, in_c, 1, 1)
                shapes[f"{prefix}.conv_shortcut.bias"] = (out_c,)
        if block_idx < len(rev_channels) - 1:
            up = f"decoder.up_blocks.{block_idx}.upsamplers.0.conv"
            shapes[f"{up}.weight"] = (out_c, out_c, 3, 3)
            shapes[f"{up}.bias"] = (out_c,)
        prev_c = out_c
    shapes["decoder.conv_norm_out.weight"] = (prev_c,)
    shapes["decoder.conv_norm_out.bias"] = (prev_c,)
    shapes["decoder.conv_out.weight"] = (cfg.out_channels, prev_c, 3, 3)
    shapes["decoder.conv_out.bias"] = (cfg.out_channels,)
    return shapes


_MARKER = object()
_LITERAL_OPS = frozenset(
    {"BININT", "BININT1", "BININT2", "LONG1", "BINUNICODE", "SHORT_BINUNICODE"}
)
_CONST_OPS: dict[str, Any] = {"NEWFALSE": False, "NEWTRUE": True, "NONE": None}


def _pop_to_mark(stack: list[Any], label: str) -> list[Any]:
    for idx in range(len(stack) - 1, -1, -1):
        if stack[idx] is _MARKER:
            items = stack[idx + 1 :]
            del stack[idx:]
            return items
    raise ValueError(f"{label}: unmatched MARK in checkpoint header")


def _apply_header_global(
    arg: Any, allowed_dtypes: dict[str, tuple[object, int]], label: str
) -> tuple[Any, ...]:
    mod, attr = str(arg).split(" ", 1)
    if (mod, attr) == ("collections", "OrderedDict"):
        return ("TAG_ODICT",)
    if (mod, attr) == ("torch._utils", "_rebuild_tensor_v2"):
        return ("TAG_REBUILD",)
    if mod == "torch" and attr in allowed_dtypes:
        return ("TAG_STORAGE_CLS", attr)
    raise ValueError(f"{label}: unsupported header symbol {mod}.{attr}")


def _apply_header_persid(
    pid: Any, allowed_dtypes: dict[str, tuple[object, int]], label: str
) -> tuple[Any, ...]:
    if (
        not isinstance(pid, tuple)
        or len(pid) != 5
        or pid[0] != "storage"
        or not (isinstance(pid[1], tuple) and len(pid[1]) == 2 and pid[1][0] == "TAG_STORAGE_CLS")
        or not isinstance(pid[2], str)
        or type(pid[4]) is not int
        or pid[4] < 0
    ):
        raise ValueError(f"{label}: invalid persistent storage descriptor")
    dtype, itemsize = allowed_dtypes[pid[1][1]]
    return ("STORAGE", (dtype, itemsize, pid[2], pid[4]))


def _apply_header_reduce(fn: Any, args: Any, label: str) -> Any:
    if fn == ("TAG_ODICT",) and args == ():
        return {}
    if (
        fn == ("TAG_REBUILD",)
        and isinstance(args, tuple)
        and len(args) in (6, 7)
        and isinstance(args[0], tuple)
        and len(args[0]) == 2
        and args[0][0] == "STORAGE"
        and type(args[4]) is bool
        and isinstance(args[5], dict)
        and not args[5]
        and (len(args) == 6 or args[6] is None)
    ):
        return ("TENSOR", args[0][1], args[1], args[2], args[3])
    raise ValueError(f"{label}: unsupported header constructor call or tensor metadata")


def _apply_setitems(stack: list[Any], items: list[Any], label: str) -> None:
    target = stack[-1]
    if not isinstance(target, dict) or len(items) % 2 != 0:
        raise ValueError(f"{label}: malformed SETITEMS in header")
    for idx in range(0, len(items), 2):
        key = items[idx]
        if not isinstance(key, str):
            raise ValueError(f"{label}: non-string dictionary key in header")
        if key in target:
            raise ValueError(f"{label}: duplicate tensor key {key!r} in header")
        target[key] = items[idx + 1]


def _apply_tuple_op(name: str, stack: list[Any], label: str) -> None:
    if name == "EMPTY_TUPLE":
        stack.append(())
    elif name == "TUPLE1":
        stack.append((stack.pop(),))
    elif name == "TUPLE2":
        b, a = stack.pop(), stack.pop()
        stack.append((a, b))
    elif name == "TUPLE3":
        c, b, a = stack.pop(), stack.pop(), stack.pop()
        stack.append((a, b, c))
    else:
        stack.append(tuple(_pop_to_mark(stack, label)))


def _apply_memo_op(name: str, arg: Any, stack: list[Any], memo: dict[int, Any], label: str) -> None:
    if name in ("BINPUT", "LONG_BINPUT"):
        memo[int(arg)] = stack[-1]
    elif name == "MEMOIZE":
        memo[len(memo)] = stack[-1]
    else:
        if int(arg) not in memo:
            raise ValueError(f"{label}: invalid memo reference in header")
        stack.append(memo[int(arg)])


def _apply_dict_op(name: str, stack: list[Any], label: str) -> None:
    if name == "EMPTY_DICT":
        stack.append({})
    elif name == "SETITEM":
        val, key = stack.pop(), stack.pop()
        _apply_setitems(stack, [key, val], label)
    elif name == "SETITEMS":
        _apply_setitems(stack, _pop_to_mark(stack, label), label)
    else:
        state, target = stack.pop(), stack.pop()
        if not isinstance(target, dict) or not isinstance(state, dict):
            raise ValueError(f"{label}: unsupported BUILD state in header")
        # OrderedDict BUILD sets instance metadata (_metadata), not state_dict tensor entries.
        stack.append(target)


def _step_pkl_token(
    name: str,
    arg: Any,
    stack: list[Any],
    memo: dict[int, Any],
    allowed_dtypes: dict[str, tuple[object, int]],
    label: str,
) -> bool:
    if name in ("PROTO", "FRAME"):
        return False
    if name == "STOP":
        return True
    if name == "MARK":
        stack.append(_MARKER)
    elif name in _LITERAL_OPS:
        stack.append(arg)
    elif name in _CONST_OPS:
        stack.append(_CONST_OPS[name])
    elif name in ("EMPTY_TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "TUPLE"):
        _apply_tuple_op(name, stack, label)
    elif name in ("EMPTY_DICT", "SETITEM", "SETITEMS", "BUILD"):
        _apply_dict_op(name, stack, label)
    elif name in ("BINPUT", "LONG_BINPUT", "MEMOIZE", "BINGET", "LONG_BINGET"):
        _apply_memo_op(name, arg, stack, memo, label)
    elif name == "GLOBAL":
        stack.append(_apply_header_global(arg, allowed_dtypes, label))
    elif name == "BINPERSID":
        stack.append(_apply_header_persid(stack.pop(), allowed_dtypes, label))
    elif name == "REDUCE":
        args, fn = stack.pop(), stack.pop()
        stack.append(_apply_header_reduce(fn, args, label))
    else:
        raise ValueError(f"{label}: disallowed header opcode {name}")
    return False


def _parse_torch_pkl_records(
    pkl_bytes: bytes, label: str, allowed_dtypes: dict[str, tuple[object, int]]
) -> dict[str, tuple[tuple[object, int, str, int], int, tuple[int, ...], tuple[int, ...]]]:
    """Tokenize ``data.pkl`` passively via ``pickletools.genops`` without executing code."""
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    stopped = False
    for op, arg, _pos in pickletools.genops(io.BytesIO(pkl_bytes)):
        if _step_pkl_token(op.name, arg, stack, memo, allowed_dtypes, label):
            stopped = True
            break
    if not stopped or len(stack) != 1 or not isinstance(stack[0], dict) or not stack[0]:
        raise ValueError(f"{label}: checkpoint header must be a non-empty dictionary")
    out: dict[str, tuple[tuple[object, int, str, int], int, tuple[int, ...], tuple[int, ...]]] = {}
    for key, rec in stack[0].items():
        if not (isinstance(rec, tuple) and len(rec) == 5 and rec[0] == "TENSOR"):
            raise ValueError(f"{label}: entry {key!r} is not a valid tensor record")
        out[key] = (rec[1], rec[2], rec[3], rec[4])
    return out


def _inspect_zip_header_only(
    archive: zipfile.ZipFile, label: str
) -> tuple[
    dict[str, tuple[tuple[int, ...], object, str, int, int]],
    dict[str, str],
    dict[str, int],
]:
    """Inspect ``archive`` central directory and ``data.pkl`` passively without code execution."""
    import torch

    infos = archive.infolist()
    total_uncompressed = 0
    pkl_info = None
    archive_prefix: str | None = None
    storage_bytes: dict[str, int] = {}
    storage_filenames: dict[str, str] = {}
    for info in infos:
        if info.file_size < 0 or info.compress_size < 0:
            raise ValueError(f"{label}: invalid ZIP entry size in {info.filename!r}")
        if info.compress_type != zipfile.ZIP_STORED or info.compress_size != info.file_size:
            raise ValueError(f"{label}: unsupported compressed ZIP member {info.filename!r}")
        total_uncompressed += info.file_size
        if total_uncompressed > MAX_CHECKPOINT_BYTES:
            raise ValueError(f"{label}: total uncompressed archive exceeds {MAX_CHECKPOINT_BYTES}")
        if "/" not in info.filename:
            raise ValueError(f"{label}: ZIP member {info.filename!r} lacks archive root directory")
        root_dir, rel = info.filename.split("/", 1)
        if not root_dir or (archive_prefix is not None and root_dir != archive_prefix):
            raise ValueError(f"{label}: inconsistent ZIP archive root in {info.filename!r}")
        archive_prefix = root_dir
        if rel == "data.pkl":
            if pkl_info is not None:
                raise ValueError(f"{label}: multiple data.pkl entries in archive")
            pkl_info = info
        elif rel == "byteorder":
            if info.file_size <= 0 or info.file_size > 32:
                raise ValueError(f"{label}: invalid byteorder record size")
            if archive.read(info).strip() != sys.byteorder.encode("ascii"):
                raise ValueError(
                    f"{label}: unsupported checkpoint byteorder (expected {sys.byteorder})"
                )
        elif rel.startswith("data/"):
            key = rel[5:]
            if not key or "/" in key or key in storage_bytes:
                raise ValueError(f"{label}: invalid storage entry {info.filename!r}")
            storage_bytes[key] = info.file_size
            storage_filenames[key] = info.filename

    if pkl_info is None or pkl_info.file_size <= 0 or pkl_info.file_size > MAX_PICKLE_HEADER_BYTES:
        raise ValueError(f"{label}: missing or oversized data.pkl header")
    pkl_bytes = archive.read(pkl_info)

    allowed_dtypes: dict[str, tuple[object, int]] = {
        "FloatStorage": (torch.float32, 4),
        "HalfStorage": (torch.float16, 2),
        "BFloat16Storage": (torch.bfloat16, 2),
    }
    raw_records = _parse_torch_pkl_records(pkl_bytes, label, allowed_dtypes)

    header: dict[str, tuple[tuple[int, ...], object, str, int, int]] = {}
    seen_storage_types: dict[str, tuple[object, int]] = {}
    for key, (storage_meta, offset, size, stride) in raw_records.items():
        if (
            type(offset) is not int
            or offset < 0
            or not isinstance(size, tuple)
            or not (1 <= len(size) <= 4)
            or any(type(d) is not int or not (0 <= d <= 65_536) for d in size)
            or not isinstance(stride, tuple)
            or len(stride) != len(size)
            or any(type(s) is not int or not (0 <= s <= MAX_CHECKPOINT_BYTES) for s in stride)
        ):
            raise ValueError(f"{label}/{key}: malformed tensor shape, stride, or offset")
        expected_stride: list[int] = [1] * len(size)
        for axis in range(len(size) - 2, -1, -1):
            expected_stride[axis] = expected_stride[axis + 1] * max(size[axis + 1], 1)
        if any(
            size[axis] > 1 and stride[axis] != expected_stride[axis] for axis in range(len(size))
        ):
            raise ValueError(f"{label}/{key}: non-contiguous tensor stride {stride} for {size}")
        dtype, itemsize, storage_key, storage_numel = storage_meta
        prev_storage = seen_storage_types.get(storage_key)
        if prev_storage is not None and prev_storage != (dtype, storage_numel):
            raise ValueError(
                f"{label}/{key}: conflicting storage dtype or element count on {storage_key!r}"
            )
        seen_storage_types[storage_key] = (dtype, storage_numel)
        numel = math.prod(size)
        if numel == 0:
            if offset > storage_numel:
                raise ValueError(f"{label}/{key}: empty tensor offset exceeds storage")
        else:
            max_index = offset + sum((d - 1) * s for d, s in zip(size, stride))
            if max_index >= storage_numel or offset + numel > storage_numel:
                raise ValueError(f"{label}/{key}: tensor span exceeds declared storage elements")
        actual_bytes = storage_bytes.get(storage_key, -1)
        if actual_bytes != storage_numel * itemsize:
            raise ValueError(f"{label}/{key}: backing storage byte size mismatch")
        header[key] = (tuple(size), dtype, storage_key, offset * itemsize, numel * itemsize)
    return header, storage_filenames, storage_bytes


def _walk_zip_central_directory(
    handle, cd_offset: int, cd_size: int, expected_entries: int, label: str
) -> None:
    handle.seek(cd_offset)
    cd_buf = handle.read(cd_size)
    if len(cd_buf) != cd_size:
        raise ValueError(f"{label}: truncated ZIP central directory")
    pos = 0
    actual_entries = 0
    while pos < cd_size:
        if pos + 46 > cd_size or cd_buf[pos : pos + 4] != b"PK\x01\x02":
            raise ValueError(f"{label}: malformed ZIP central directory entry header")
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", cd_buf, pos + 28)
        pos += 46 + name_len + extra_len + comment_len
        actual_entries += 1
        if pos > cd_size or actual_entries > MAX_ZIP_ENTRIES:
            raise ValueError(f"{label}: ZIP central directory exceeds entry limit")
    if pos != cd_size or actual_entries != expected_entries:
        raise ValueError(f"{label}: ZIP central directory entry count mismatch")


def _read_zip64_eocd(
    handle, tail: bytes, eocd_pos: int, file_size: int, classic: tuple[int, int, int], label: str
) -> tuple[int, int, int]:
    entries_16, cd_size_32, cd_offset_32 = classic
    expected_z64_off = file_size - len(tail) + eocd_pos - 76
    z64_off = struct.unpack_from("<Q", tail, eocd_pos - 12)[0]
    if expected_z64_off < 0 or z64_off != expected_z64_off:
        raise ValueError(f"{label}: ZIP64 EOCD offset does not match physical trailer layout")
    handle.seek(z64_off)
    z64_buf = handle.read(56)
    if len(z64_buf) < 56 or z64_buf[:4] != b"PK\x06\x06":
        raise ValueError(f"{label}: invalid ZIP64 EOCD signature")
    entries, cd_size, cd_offset = struct.unpack_from("<QQQ", z64_buf, 32)
    if (
        (entries_16 != 0xFFFF and entries != entries_16)
        or (cd_size_32 != 0xFFFFFFFF and cd_size != cd_size_32)
        or (cd_offset_32 != 0xFFFFFFFF and cd_offset != cd_offset_32)
        or cd_offset + cd_size != z64_off
    ):
        raise ValueError(f"{label}: inconsistent classic vs ZIP64 central directory metadata")
    return entries, cd_size, cd_offset


def _validate_zip_eocd_bounds(handle, file_size: int, label: str) -> None:
    """Bound ZIP central-directory size and entry count before ZipFile opens it."""
    tail_len = min(file_size, 65557)
    handle.seek(file_size - tail_len)
    tail = handle.read(tail_len)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0 or len(tail) - eocd_pos < 22:
        raise ValueError(f"{label}: expected a PyTorch ZIP archive")
    comment_len = struct.unpack_from("<H", tail, eocd_pos + 20)[0]
    if eocd_pos + 22 + comment_len != len(tail):
        raise ValueError(f"{label}: malformed ZIP end-of-central-directory record")
    _, _, _, _, entries_16, cd_size_32, cd_offset_32 = struct.unpack_from(
        "<4sHHHHII", tail, eocd_pos
    )
    entries, cd_size, cd_offset = int(entries_16), int(cd_size_32), int(cd_offset_32)
    has_zip64_locator = eocd_pos >= 20 and tail[eocd_pos - 20 : eocd_pos - 16] == b"PK\x06\x07"
    need_zip64 = entries_16 == 0xFFFF or cd_size_32 == 0xFFFFFFFF or cd_offset_32 == 0xFFFFFFFF
    if need_zip64 and not has_zip64_locator:
        raise ValueError(f"{label}: missing ZIP64 end-of-central-directory locator")
    trailer_start = file_size - len(tail) + eocd_pos
    if has_zip64_locator:
        entries, cd_size, cd_offset = _read_zip64_eocd(
            handle, tail, eocd_pos, file_size, (entries_16, cd_size_32, cd_offset_32), label
        )
        trailer_start -= 76
    if (
        not (0 < entries <= MAX_ZIP_ENTRIES)
        or not (0 < cd_size <= MAX_ZIP_CD_BYTES)
        or cd_offset < 0
        or cd_offset + cd_size != trailer_start
    ):
        raise ValueError(f"{label}: ZIP central directory bounds out of range")
    _walk_zip_central_directory(handle, cd_offset, cd_size, entries, label)
    handle.seek(0)


def _stream_storage_slices(
    archive: zipfile.ZipFile,
    filename: str,
    slices: list[tuple[int, int, str, tuple[int, ...], object]],
) -> list[tuple[str, tuple[int, ...], object, bytes]]:
    """Read non-overlapping ``slices`` from ``filename`` in a single forward pass."""
    ordered = sorted(slices, key=lambda item: (item[0], item[1]))
    results: list[tuple[str, tuple[int, ...], object, bytes]] = []
    with archive.open(filename, mode="r") as stream:
        cursor = 0
        for byte_offset, byte_len, key, shape, storage_dtype in ordered:
            if byte_offset < cursor:
                raise ValueError(f"{filename}: overlapping tensor slices in shared storage")
            skip = byte_offset - cursor
            while skip > 0:
                chunk = stream.read(min(skip, 1024 * 1024))
                if not chunk:
                    raise ValueError(f"{filename}: unexpected EOF before tensor slice offset")
                skip -= len(chunk)
                cursor += len(chunk)
            data = stream.read(byte_len)
            if len(data) != byte_len:
                raise ValueError(f"{filename}: truncated tensor slice")
            cursor += byte_len
            results.append((key, shape, storage_dtype, data))
        # Drain any trailing alignment bytes through EOF so zipfile verifies the member CRC-32.
        while stream.read(1024 * 1024):
            pass
    return results


def _open_torch_checkpoint(
    path: Path,
    expected_fn,
    *,
    ignored_prefixes: tuple[str, ...] = (),
    canonical_renames: dict[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Validate ZIP header metadata then stream only the expected tensor slices."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("dit requires torch in the build environment") from error

    if not path.is_file():
        raise FileNotFoundError(f"required PyTorch checkpoint is missing: {path}")

    with path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        if stat.st_size <= 0 or stat.st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError(
                f"{path.name}: file size {stat.st_size} outside (0, {MAX_CHECKPOINT_BYTES}]"
            )
        _validate_zip_eocd_bounds(handle, stat.st_size, path.name)

        with zipfile.ZipFile(handle, mode="r") as archive:
            raw_header, storage_filenames, storage_bytes = _inspect_zip_header_only(
                archive, path.name
            )
            filtered_shapes: dict[str, tuple[int, ...]] = {}
            for key, info in raw_header.items():
                if any(key.startswith(prefix) for prefix in ignored_prefixes):
                    continue
                filtered_shapes[key] = info[0]

            expected, rename_map = expected_fn(set(filtered_shapes.keys()))
            if canonical_renames is not None:
                rename_map = {**canonical_renames, **rename_map}

            missing = expected.keys() - filtered_shapes.keys()
            extra = filtered_shapes.keys() - expected.keys()
            if missing or extra:
                raise ValueError(
                    f"{path.name}: weight mismatch (missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]})"
                )

            used_bytes_by_storage: dict[str, int] = {}
            for key, shape in expected.items():
                actual_shape, _dtype, storage_key, _boff, blen = raw_header[key]
                if actual_shape != shape:
                    raise ValueError(
                        f"{path.name}/{key}: expected shape {shape}, got {actual_shape}"
                    )
                used_bytes_by_storage[storage_key] = (
                    used_bytes_by_storage.get(storage_key, 0) + blen
                )

            # Reject oversized backing storages before reading any tensor data.
            for storage_key, used_bytes in used_bytes_by_storage.items():
                if storage_bytes[storage_key] > used_bytes + 4096:
                    raise ValueError(
                        f"{path.name}: backing storage {storage_key!r} ({storage_bytes[storage_key]} B) "
                        f"exceeds referenced tensor bytes ({used_bytes} B)"
                    )

            # Group expected slices by backing storage so each ZIP entry is opened and read once.
            grouped: dict[str, list[tuple[int, int, str, tuple[int, ...], object]]] = {}
            weights: dict[str, np.ndarray] = {}
            for key, shape in expected.items():
                _, storage_dtype, storage_key, byte_offset, byte_len = raw_header[key]
                if byte_len == 0:
                    weights[rename_map.get(key, key)] = np.zeros(shape, dtype=np.float32)
                else:
                    grouped.setdefault(storage_key, []).append(
                        (byte_offset, byte_len, key, shape, storage_dtype)
                    )

            for storage_key, reqs in grouped.items():
                for key, shape, storage_dtype, raw in _stream_storage_slices(
                    archive, storage_filenames[storage_key], reqs
                ):
                    tensor = torch.frombuffer(bytearray(raw), dtype=storage_dtype).reshape(shape)
                    array = np.ascontiguousarray(tensor.to(torch.float32).numpy())
                    if not np.isfinite(array).all():
                        raise ValueError(f"{path.name}/{key}: contains non-finite weight values")
                    weights[rename_map.get(key, key)] = array
            return weights


def load_transformer_weights(root: Path, cfg: TransformerConfig) -> dict[str, np.ndarray]:
    expected = expected_transformer_shapes(cfg)
    return _open_torch_checkpoint(
        root / "transformer" / "diffusion_pytorch_model.bin",
        lambda _keys: (expected, {}),
    )


def load_vae_decoder_weights(root: Path, cfg: VaeConfig) -> dict[str, np.ndarray]:
    def resolve_expected(keys: set[str]):
        legacy = "decoder.mid_block.attentions.0.query.weight" in keys
        shapes = expected_vae_decoder_shapes(cfg, legacy_mid_attention=legacy)
        renames = {}
        if cfg.mid_block_add_attention and legacy:
            base = "decoder.mid_block.attentions.0"
            for old, new in (
                ("query", "to_q"),
                ("key", "to_k"),
                ("value", "to_v"),
                ("proj_attn", "to_out.0"),
            ):
                renames[f"{base}.{old}.weight"] = f"{base}.{new}.weight"
                renames[f"{base}.{old}.bias"] = f"{base}.{new}.bias"
        return shapes, renames

    return _open_torch_checkpoint(
        root / "vae" / "diffusion_pytorch_model.bin",
        resolve_expected,
        ignored_prefixes=("encoder.", "quant_conv."),
    )
