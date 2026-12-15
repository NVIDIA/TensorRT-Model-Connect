# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict checkpoint configuration and safetensors validation for Kandinsky ImageSR 2.0."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ml_dtypes  # noqa: F401 - registers bfloat16 with numpy
import numpy as np
from safetensors import safe_open

CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
LEGACY_X1_CREATIVITY_TIMESTEPS: tuple[float, ...] = (
    0.005,
    0.01,
    0.015,
    0.02,
    0.025,
    0.035,
    0.05,
    0.07,
    0.10,
)
DEFAULT_UPSCALE_FACTORS: tuple[int, ...] = (1, 2, 4)
DEFAULT_TILE_SIZE = 1024
DEFAULT_OVERLAP = 0.25
DEFAULT_SCALE_FACTOR: tuple[float, float, float] = (1.0, 1.0, 1.0)
DEFAULT_TIMESTEPS: dict[int, float] = {
    factor: values[4] for factor, values in CREATIVITY_TIMESTEPS.items()
}
MAX_TILE_SIZE = 2048
MAX_LATENT_CHANNELS = 64
MAX_MODEL_DIM = 16384
MAX_TIME_DIM = 8192
MAX_FF_DIM = 65536
MAX_VISUAL_BLOCKS = 256
MAX_BAKED_TIMESTEPS = 256
MAX_DIT_CHUNKS = 64
EXPECTED_VAE_NUM_STAGES = 4
MAX_VAE_BLOCK_CHANNELS = 2048
MAX_VAE_LAYERS_PER_BLOCK = 8
MAX_VAE_MID_ATTN_SCORE_BYTES = 1 << 30
_TIMESTEP_TOL = 1e-6


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        out[key] = value
    return out


def read_strict_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file missing: {path}")
    raw = path.read_text(encoding="utf-8")
    doc = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return doc


def _require_int(obj: dict[str, Any], key: str, *, min_value: int | None = None) -> int:
    if key not in obj:
        raise ValueError(f"Missing required integer key {key!r}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected integer for {key!r}, got {type(val).__name__}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{key!r} must be >= {min_value}, got {val}")
    return val


def _require_bool(obj: dict[str, Any], key: str) -> bool:
    if key not in obj:
        raise ValueError(f"Missing required boolean key {key!r}")
    val = obj[key]
    if not isinstance(val, bool):
        raise ValueError(f"Expected boolean for {key!r}, got {type(val).__name__}")
    return val


def _require_float(obj: dict[str, Any], key: str) -> float:
    if key not in obj:
        raise ValueError(f"Missing required numeric key {key!r}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected finite number for {key!r}, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{key!r} must be finite, got {val!r}")
    return fval


def _require_str(obj: dict[str, Any], key: str) -> str:
    if key not in obj:
        raise ValueError(f"Missing required string key {key!r}")
    val = obj[key]
    if not isinstance(val, str):
        raise ValueError(f"Expected string for {key!r}, got {type(val).__name__}")
    return val


def _require_int_list(
    obj: dict[str, Any], key: str, *, exact_len: int | None = None, min_value: int = 1
) -> tuple[int, ...]:
    if key not in obj or not isinstance(obj[key], list):
        raise ValueError(f"Expected list of integers for {key!r}")
    items = obj[key]
    if exact_len is not None and len(items) != exact_len:
        raise ValueError(f"{key!r} must have length {exact_len}, got {len(items)}")
    if not items:
        raise ValueError(f"{key!r} must not be empty")
    out: list[int] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int) or item < min_value:
            raise ValueError(f"Invalid integer entry {item!r} in {key!r}")
        out.append(item)
    return tuple(out)


def _require_float_list(
    obj: dict[str, Any], key: str, *, exact_len: int | None = None
) -> tuple[float, ...]:
    if key not in obj or not isinstance(obj[key], list):
        raise ValueError(f"Expected list of numbers for {key!r}")
    items = obj[key]
    if exact_len is not None and len(items) != exact_len:
        raise ValueError(f"{key!r} must have length {exact_len}, got {len(items)}")
    if not items:
        raise ValueError(f"{key!r} must not be empty")
    out: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Invalid numeric entry {item!r} in {key!r}")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite entry {item!r} in {key!r}")
        out.append(fval)
    return tuple(out)


@dataclass(frozen=True)
class TransformerConfig:
    in_visual_dim: int
    out_visual_dim: int
    time_dim: int
    patch_size: tuple[int, int, int]
    model_dim: int
    ff_dim: int
    num_visual_blocks: int
    axes_dims: tuple[int, int, int]
    visual_cond: bool
    attention_type: str
    baked_timesteps: tuple[float, ...]
    baked_latent_size: int
    baked_visual_modulation: bool

    @property
    def head_dim(self) -> int:
        return sum(self.axes_dims)

    @property
    def num_heads(self) -> int:
        return self.model_dim // self.head_dim

    @property
    def num_timesteps(self) -> int:
        return len(self.baked_timesteps)

    @property
    def grid_h(self) -> int:
        return self.baked_latent_size // self.patch_size[1]

    @property
    def grid_w(self) -> int:
        return self.baked_latent_size // self.patch_size[2]

    @property
    def seq_len(self) -> int:
        return self.grid_h * self.grid_w


@dataclass(frozen=True)
class VaeConfig:
    in_channels: int
    out_channels: int
    latent_channels: int
    block_out_channels: tuple[int, ...]
    layers_per_block: int
    norm_num_groups: int
    act_fn: str
    scaling_factor: float
    down_block_types: tuple[str, ...]
    up_block_types: tuple[str, ...]
    mid_block_add_attention: bool
    use_quant_conv: bool
    use_post_quant_conv: bool

    @property
    def spatial_downsample_factor(self) -> int:
        return 1 << (len(self.block_out_channels) - 1)


@dataclass(frozen=True)
class PipelineConfig:
    upscale_factors: tuple[int, ...]
    one_step_t_by_factor: dict[int, float]
    tile_size: int
    overlap: float
    scale_factor: tuple[float, float, float]
    transformer: TransformerConfig
    vae: VaeConfig


def parse_transformer_config(doc: dict[str, Any]) -> TransformerConfig:
    class_name = _require_str(doc, "_class_name")
    if class_name != "KandinskyImageSRBakedTransformer3DModel":
        raise ValueError(f"Unsupported transformer class: {class_name!r}")
    attention_type = _require_str(doc, "attention_type") if "attention_type" in doc else "regular"
    if attention_type != "regular":
        raise ValueError(f"Only attention_type='regular' is supported, got {attention_type!r}")
    visual_cond = _require_bool(doc, "visual_cond") if "visual_cond" in doc else False
    if visual_cond:
        raise ValueError("visual_cond=True is not supported by kandinsky_imagesr")
    baked_visual_modulation = _require_bool(doc, "baked_visual_modulation")
    if not baked_visual_modulation:
        raise ValueError("kandinsky_imagesr requires baked_visual_modulation=True")

    in_visual_dim = _require_int(doc, "in_visual_dim", min_value=1)
    out_visual_dim = _require_int(doc, "out_visual_dim", min_value=1)
    if in_visual_dim > MAX_LATENT_CHANNELS or out_visual_dim > MAX_LATENT_CHANNELS:
        raise ValueError(
            f"Visual dims ({in_visual_dim}, {out_visual_dim}) exceed limit {MAX_LATENT_CHANNELS}"
        )
    time_dim = _require_int(doc, "time_dim", min_value=1)
    if time_dim > MAX_TIME_DIM:
        raise ValueError(f"time_dim={time_dim} exceeds limit {MAX_TIME_DIM}")
    model_dim = _require_int(doc, "model_dim", min_value=1)
    if model_dim > MAX_MODEL_DIM:
        raise ValueError(f"model_dim={model_dim} exceeds limit {MAX_MODEL_DIM}")
    ff_dim = _require_int(doc, "ff_dim", min_value=1)
    if ff_dim > MAX_FF_DIM:
        raise ValueError(f"ff_dim={ff_dim} exceeds limit {MAX_FF_DIM}")
    num_visual_blocks = _require_int(doc, "num_visual_blocks", min_value=1)
    if num_visual_blocks > MAX_VISUAL_BLOCKS:
        raise ValueError(f"num_visual_blocks={num_visual_blocks} exceeds limit {MAX_VISUAL_BLOCKS}")
    baked_latent_size = _require_int(doc, "baked_latent_size", min_value=2)
    patch_size = _require_int_list(doc, "patch_size", exact_len=3, min_value=1)
    if patch_size[0] != 1:
        raise ValueError(f"ImageSR requires patch_size[0] == 1, got {patch_size}")
    if baked_latent_size % patch_size[1] != 0 or baked_latent_size % patch_size[2] != 0:
        raise ValueError(
            f"baked_latent_size={baked_latent_size} must be divisible by patch_size={patch_size}"
        )
    axes_dims = _require_int_list(doc, "axes_dims", exact_len=3, min_value=2)
    if any(d % 2 != 0 for d in axes_dims):
        raise ValueError(f"Every axes_dims entry must be even, got {axes_dims}")
    head_dim = sum(axes_dims)
    if model_dim % head_dim != 0:
        raise ValueError(f"model_dim={model_dim} must be divisible by head_dim={head_dim}")
    if head_dim > 256:
        raise ValueError(f"Unsupported transformer head_dim={head_dim} > 256")
    if max(baked_latent_size // patch_size[1], baked_latent_size // patch_size[2]) > 128:
        raise ValueError("Grid size exceeds Kandinsky5RoPE3D max_pos=128")

    baked_timesteps = _require_float_list(doc, "baked_timesteps")
    if len(baked_timesteps) > MAX_BAKED_TIMESTEPS:
        raise ValueError(
            f"baked_timesteps count {len(baked_timesteps)} exceeds limit {MAX_BAKED_TIMESTEPS}"
        )
    for idx, t_val in enumerate(baked_timesteps):
        if not (0.0 < t_val < 1.0):
            raise ValueError(f"baked_timesteps[{idx}] must lie in (0, 1), got {t_val}")
        for prev in baked_timesteps[:idx]:
            if abs(t_val - prev) <= _TIMESTEP_TOL:
                raise ValueError(f"Duplicate or ambiguous baked_timesteps entry: {t_val}")

    return TransformerConfig(
        in_visual_dim=in_visual_dim,
        out_visual_dim=out_visual_dim,
        time_dim=time_dim,
        patch_size=(patch_size[0], patch_size[1], patch_size[2]),
        model_dim=model_dim,
        ff_dim=ff_dim,
        num_visual_blocks=num_visual_blocks,
        axes_dims=(axes_dims[0], axes_dims[1], axes_dims[2]),
        visual_cond=visual_cond,
        attention_type=attention_type,
        baked_timesteps=baked_timesteps,
        baked_latent_size=baked_latent_size,
        baked_visual_modulation=baked_visual_modulation,
    )


def parse_vae_config(doc: dict[str, Any]) -> VaeConfig:
    class_name = _require_str(doc, "_class_name")
    if class_name != "AutoencoderKL":
        raise ValueError(f"Unsupported VAE class: {class_name!r}")
    in_channels = _require_int(doc, "in_channels", min_value=1)
    out_channels = _require_int(doc, "out_channels", min_value=1)
    if in_channels != 3 or out_channels != 3:
        raise ValueError(
            f"Expected 3 RGB channels in VAE, got in={in_channels}, out={out_channels}"
        )
    latent_channels = _require_int(doc, "latent_channels", min_value=1)
    if latent_channels > MAX_LATENT_CHANNELS:
        raise ValueError(
            f"VAE latent_channels={latent_channels} exceeds limit {MAX_LATENT_CHANNELS}"
        )
    block_out_channels = _require_int_list(
        doc, "block_out_channels", exact_len=EXPECTED_VAE_NUM_STAGES, min_value=1
    )
    if any(ch > MAX_VAE_BLOCK_CHANNELS for ch in block_out_channels):
        raise ValueError(
            f"VAE block_out_channels={block_out_channels} exceeds limit {MAX_VAE_BLOCK_CHANNELS}"
        )
    layers_per_block = _require_int(doc, "layers_per_block", min_value=1)
    if layers_per_block > MAX_VAE_LAYERS_PER_BLOCK:
        raise ValueError(
            f"VAE layers_per_block={layers_per_block} exceeds limit {MAX_VAE_LAYERS_PER_BLOCK}"
        )
    norm_num_groups = _require_int(doc, "norm_num_groups", min_value=1)
    if any(ch % norm_num_groups != 0 for ch in block_out_channels):
        raise ValueError(
            f"All block_out_channels={block_out_channels} must be divisible by norm_num_groups={norm_num_groups}"
        )
    act_fn = _require_str(doc, "act_fn")
    if act_fn != "silu":
        raise ValueError(f"Unsupported VAE activation {act_fn!r}; only 'silu' is supported")
    scaling_factor = _require_float(doc, "scaling_factor")
    if scaling_factor <= 0.0:
        raise ValueError(f"VAE scaling_factor must be positive, got {scaling_factor}")
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        sf_f32 = float(np.float32(scaling_factor))
        inv_sf_f32 = (
            float(np.float32(1.0 / scaling_factor))
            if math.isfinite(sf_f32) and sf_f32 > 0.0
            else float("inf")
        )
    if (
        not math.isfinite(sf_f32)
        or sf_f32 <= 0.0
        or not math.isfinite(inv_sf_f32)
        or inv_sf_f32 <= 0.0
    ):
        raise ValueError(
            f"VAE scaling_factor={scaling_factor} or its reciprocal overflows or underflows float32"
        )
    if doc.get("latents_mean") is not None or doc.get("latents_std") is not None:
        raise ValueError("VAE latents_mean/latents_std are not supported")

    down_types = doc.get("down_block_types")
    up_types = doc.get("up_block_types")
    if not isinstance(down_types, list) or len(down_types) != len(block_out_channels):
        raise ValueError("down_block_types must match block_out_channels length")
    if not isinstance(up_types, list) or len(up_types) != len(block_out_channels):
        raise ValueError("up_block_types must match block_out_channels length")
    if any(t != "DownEncoderBlock2D" for t in down_types):
        raise ValueError(f"Unsupported down_block_types: {down_types!r}")
    if any(t != "UpDecoderBlock2D" for t in up_types):
        raise ValueError(f"Unsupported up_block_types: {up_types!r}")

    mid_block_add_attention = (
        True
        if "mid_block_add_attention" not in doc
        else _require_bool(doc, "mid_block_add_attention")
    )
    use_quant_conv = _require_bool(doc, "use_quant_conv")
    use_post_quant_conv = _require_bool(doc, "use_post_quant_conv")
    if use_quant_conv or use_post_quant_conv:
        raise ValueError("use_quant_conv and use_post_quant_conv must be False")

    return VaeConfig(
        in_channels=in_channels,
        out_channels=out_channels,
        latent_channels=latent_channels,
        block_out_channels=block_out_channels,
        layers_per_block=layers_per_block,
        norm_num_groups=norm_num_groups,
        act_fn=act_fn,
        scaling_factor=scaling_factor,
        down_block_types=tuple(down_types),
        up_block_types=tuple(up_types),
        mid_block_add_attention=mid_block_add_attention,
        use_quant_conv=use_quant_conv,
        use_post_quant_conv=use_post_quant_conv,
    )


def parse_pipeline_config(checkpoint_dir: Path) -> PipelineConfig:
    model_index = read_strict_json(checkpoint_dir / "model_index.json")
    class_name = _require_str(model_index, "_class_name")
    if class_name != "KandinskyImageSRPipeline":
        raise ValueError(f"Unsupported pipeline class: {class_name!r}")
    transformer_spec = model_index.get("transformer")
    if transformer_spec != ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"]:
        raise ValueError(f"Unexpected transformer entry in model_index.json: {transformer_spec!r}")
    vae_spec = model_index.get("vae")
    if vae_spec != ["diffusers", "AutoencoderKL"]:
        raise ValueError(f"Unexpected vae entry in model_index.json: {vae_spec!r}")

    transformer = parse_transformer_config(
        read_strict_json(checkpoint_dir / "transformer" / "config.json")
    )
    vae = parse_vae_config(read_strict_json(checkpoint_dir / "vae" / "config.json"))

    if (
        transformer.in_visual_dim != vae.latent_channels
        or transformer.out_visual_dim != vae.latent_channels
    ):
        raise ValueError(
            f"Transformer visual dims ({transformer.in_visual_dim}, {transformer.out_visual_dim}) "
            f"must match VAE latent_channels ({vae.latent_channels})"
        )

    if "upscale_factors" in model_index:
        upscale_factors = _require_int_list(model_index, "upscale_factors", min_value=1)
    else:
        upscale_factors = DEFAULT_UPSCALE_FACTORS
    if len(set(upscale_factors)) != len(upscale_factors):
        raise ValueError(f"Duplicate upscale_factors: {upscale_factors}")

    tile_size = (
        _require_int(model_index, "tile_size", min_value=8)
        if "tile_size" in model_index
        else DEFAULT_TILE_SIZE
    )
    if tile_size > MAX_TILE_SIZE:
        raise ValueError(f"tile_size={tile_size} exceeds runtime limit {MAX_TILE_SIZE}")
    expected_tile_size = transformer.baked_latent_size * vae.spatial_downsample_factor
    if tile_size != expected_tile_size:
        raise ValueError(
            f"tile_size={tile_size} must equal baked_latent_size * {vae.spatial_downsample_factor} "
            f"({expected_tile_size})"
        )
    if vae.mid_block_add_attention:
        attn_positions = transformer.baked_latent_size * transformer.baked_latent_size
        attn_score_bytes = attn_positions * attn_positions * 4
        if attn_score_bytes > MAX_VAE_MID_ATTN_SCORE_BYTES:
            raise ValueError(
                f"VAE mid-block attention score tensor for tile_size={tile_size} "
                f"({attn_score_bytes} bytes) exceeds limit {MAX_VAE_MID_ATTN_SCORE_BYTES}"
            )
    for factor in upscale_factors:
        if factor > tile_size or tile_size % factor != 0:
            raise ValueError(f"tile_size={tile_size} must be divisible by upscale_factor={factor}")

    overlap = (
        _require_float(model_index, "overlap") if "overlap" in model_index else DEFAULT_OVERLAP
    )
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must lie in [0, 1), got {overlap}")

    scale_factor = (
        _require_float_list(model_index, "scale_factor", exact_len=3)
        if "scale_factor" in model_index
        else DEFAULT_SCALE_FACTOR
    )
    grid_max = (
        0,
        transformer.baked_latent_size // transformer.patch_size[1] - 1,
        transformer.baked_latent_size // transformer.patch_size[2] - 1,
    )
    for axis_idx, s_val in enumerate(scale_factor):
        if s_val <= 0.0:
            raise ValueError(f"scale_factor entries must be positive, got {scale_factor}")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            s_f32 = float(np.float32(s_val))
            last_angle = (
                float(np.float32(grid_max[axis_idx]) / np.float32(s_f32))
                if math.isfinite(s_f32) and s_f32 > 0.0
                else float("inf")
            )
        if not math.isfinite(s_f32) or s_f32 <= 0.0:
            raise ValueError(
                f"scale_factor[{axis_idx}]={s_val} overflows or underflows float32 ({s_f32})"
            )
        if not math.isfinite(last_angle):
            raise ValueError(
                f"scale_factor[{axis_idx}]={s_val} produces non-finite RoPE angle at grid end"
            )

    raw_t_map = model_index.get("one_step_t_by_factor")
    if raw_t_map is None or (isinstance(raw_t_map, dict) and not raw_t_map):
        raw_t_map = {
            str(factor): DEFAULT_TIMESTEPS[factor]
            for factor in upscale_factors
            if factor in DEFAULT_TIMESTEPS
        }
    elif not isinstance(raw_t_map, dict):
        raise ValueError("one_step_t_by_factor must be a JSON object or null")
    if not raw_t_map:
        raise ValueError("one_step_t_by_factor must be a non-empty JSON object")
    one_step_t_by_factor: dict[int, float] = {}
    for k_str, v_raw in raw_t_map.items():
        if (
            not isinstance(k_str, str)
            or not k_str.isascii()
            or not k_str.isdigit()
            or (len(k_str) > 1 and k_str.startswith("0"))
        ):
            raise ValueError(
                f"one_step_t_by_factor key must be a canonical ASCII decimal integer: {k_str!r}"
            )
        factor_key = int(k_str)
        if factor_key < 1 or factor_key > tile_size:
            raise ValueError(f"one_step_t_by_factor key {factor_key} must lie in [1, {tile_size}]")
        if isinstance(v_raw, bool) or not isinstance(v_raw, (int, float)):
            raise ValueError(f"one_step_t_by_factor[{k_str!r}] must be numeric")
        t_val = float(v_raw)
        if not math.isfinite(t_val) or not (0.0 < t_val < 1.0):
            raise ValueError(f"one_step_t_by_factor[{k_str!r}] must lie in (0, 1), got {t_val}")
        if not any(abs(t_val - bt) <= _TIMESTEP_TOL for bt in transformer.baked_timesteps):
            raise ValueError(
                f"one_step_t_by_factor[{k_str!r}]={t_val} is not present in baked_timesteps"
            )
        one_step_t_by_factor[factor_key] = t_val

    if 1 in upscale_factors and 1 not in one_step_t_by_factor:
        default_x1 = DEFAULT_TIMESTEPS[1]
        if not any(abs(default_x1 - bt) <= _TIMESTEP_TOL for bt in transformer.baked_timesteps):
            raise ValueError(f"Default x1 timestep {default_x1} is not present in baked_timesteps")
        one_step_t_by_factor[1] = default_x1

    for factor in upscale_factors:
        if factor not in one_step_t_by_factor:
            raise ValueError(f"Missing default timestep for upscale_factor={factor}")
        if factor in CREATIVITY_TIMESTEPS:
            presets = (
                LEGACY_X1_CREATIVITY_TIMESTEPS
                if factor == 1 and one_step_t_by_factor[1] == LEGACY_X1_CREATIVITY_TIMESTEPS[4]
                else CREATIVITY_TIMESTEPS[factor]
            )
            for preset_t in presets:
                if not any(
                    abs(preset_t - bt) <= _TIMESTEP_TOL for bt in transformer.baked_timesteps
                ):
                    raise ValueError(
                        f"Advertised creativity preset {preset_t} for x{factor} is missing from baked_timesteps"
                    )

    return PipelineConfig(
        upscale_factors=upscale_factors,
        one_step_t_by_factor=one_step_t_by_factor,
        tile_size=tile_size,
        overlap=overlap,
        scale_factor=(scale_factor[0], scale_factor[1], scale_factor[2]),
        transformer=transformer,
        vae=vae,
    )


def expected_transformer_tensors(cfg: TransformerConfig) -> dict[str, tuple[int, ...]]:
    d = cfg.model_dim
    ff = cfg.ff_dim
    hd = cfg.head_dim
    td = cfg.time_dim
    nt = cfg.num_timesteps
    patch_in = math.prod(cfg.patch_size) * cfg.in_visual_dim
    patch_out = math.prod(cfg.patch_size) * cfg.out_visual_dim
    expected: dict[str, tuple[int, ...]] = {
        "time_embed_table": (nt, td),
        "visual_embeddings.in_layer.weight": (d, patch_in),
        "visual_embeddings.in_layer.bias": (d,),
        "out_layer.modulation.out_layer.weight": (2 * d, td),
        "out_layer.modulation.out_layer.bias": (2 * d,),
        "out_layer.out_layer.weight": (patch_out, d),
        "out_layer.out_layer.bias": (patch_out,),
    }
    for i in range(cfg.num_visual_blocks):
        p = f"visual_transformer_blocks.{i}"
        expected[f"{p}.visual_modulation_table"] = (nt, 6 * d)
        expected[f"{p}.xattn_bias_table"] = (nt, d)
        for proj in ("to_query", "to_key", "to_value", "out_layer"):
            expected[f"{p}.self_attention.{proj}.weight"] = (d, d)
            expected[f"{p}.self_attention.{proj}.bias"] = (d,)
        expected[f"{p}.self_attention.query_norm.weight"] = (hd,)
        expected[f"{p}.self_attention.key_norm.weight"] = (hd,)
        expected[f"{p}.feed_forward.in_layer.weight"] = (ff, d)
        expected[f"{p}.feed_forward.out_layer.weight"] = (d, ff)
    return expected


def _add_resnet_expected(
    expected: dict[str, tuple[int, ...]], prefix: str, in_ch: int, out_ch: int
) -> None:
    expected[f"{prefix}.norm1.weight"] = (in_ch,)
    expected[f"{prefix}.norm1.bias"] = (in_ch,)
    expected[f"{prefix}.conv1.weight"] = (out_ch, in_ch, 3, 3)
    expected[f"{prefix}.conv1.bias"] = (out_ch,)
    expected[f"{prefix}.norm2.weight"] = (out_ch,)
    expected[f"{prefix}.norm2.bias"] = (out_ch,)
    expected[f"{prefix}.conv2.weight"] = (out_ch, out_ch, 3, 3)
    expected[f"{prefix}.conv2.bias"] = (out_ch,)
    if in_ch != out_ch:
        expected[f"{prefix}.conv_shortcut.weight"] = (out_ch, in_ch, 1, 1)
        expected[f"{prefix}.conv_shortcut.bias"] = (out_ch,)


def _add_mid_block_expected(
    expected: dict[str, tuple[int, ...]], prefix: str, ch: int, add_attention: bool
) -> None:
    _add_resnet_expected(expected, f"{prefix}.resnets.0", ch, ch)
    _add_resnet_expected(expected, f"{prefix}.resnets.1", ch, ch)
    if add_attention:
        ap = f"{prefix}.attentions.0"
        expected[f"{ap}.group_norm.weight"] = (ch,)
        expected[f"{ap}.group_norm.bias"] = (ch,)
        for proj in ("to_q", "to_k", "to_v", "to_out.0"):
            expected[f"{ap}.{proj}.weight"] = (ch, ch)
            expected[f"{ap}.{proj}.bias"] = (ch,)


def expected_vae_tensors(cfg: VaeConfig) -> dict[str, tuple[int, ...]]:
    channels = cfg.block_out_channels
    num_blocks = len(channels)
    expected: dict[str, tuple[int, ...]] = {
        "encoder.conv_in.weight": (channels[0], cfg.in_channels, 3, 3),
        "encoder.conv_in.bias": (channels[0],),
        "encoder.conv_norm_out.weight": (channels[-1],),
        "encoder.conv_norm_out.bias": (channels[-1],),
        "encoder.conv_out.weight": (2 * cfg.latent_channels, channels[-1], 3, 3),
        "encoder.conv_out.bias": (2 * cfg.latent_channels,),
        "decoder.conv_in.weight": (channels[-1], cfg.latent_channels, 3, 3),
        "decoder.conv_in.bias": (channels[-1],),
        "decoder.conv_norm_out.weight": (channels[0],),
        "decoder.conv_norm_out.bias": (channels[0],),
        "decoder.conv_out.weight": (cfg.out_channels, channels[0], 3, 3),
        "decoder.conv_out.bias": (cfg.out_channels,),
    }
    in_ch = channels[0]
    for b_idx, out_ch in enumerate(channels):
        for r_idx in range(cfg.layers_per_block):
            _add_resnet_expected(
                expected, f"encoder.down_blocks.{b_idx}.resnets.{r_idx}", in_ch, out_ch
            )
            in_ch = out_ch
        if b_idx < num_blocks - 1:
            expected[f"encoder.down_blocks.{b_idx}.downsamplers.0.conv.weight"] = (
                out_ch,
                out_ch,
                3,
                3,
            )
            expected[f"encoder.down_blocks.{b_idx}.downsamplers.0.conv.bias"] = (out_ch,)
    _add_mid_block_expected(
        expected, "encoder.mid_block", channels[-1], cfg.mid_block_add_attention
    )

    _add_mid_block_expected(
        expected, "decoder.mid_block", channels[-1], cfg.mid_block_add_attention
    )
    rev_channels = tuple(reversed(channels))
    in_ch = rev_channels[0]
    for b_idx, out_ch in enumerate(rev_channels):
        for r_idx in range(cfg.layers_per_block + 1):
            _add_resnet_expected(
                expected, f"decoder.up_blocks.{b_idx}.resnets.{r_idx}", in_ch, out_ch
            )
            in_ch = out_ch
        if b_idx < num_blocks - 1:
            expected[f"decoder.up_blocks.{b_idx}.upsamplers.0.conv.weight"] = (
                out_ch,
                out_ch,
                3,
                3,
            )
            expected[f"decoder.up_blocks.{b_idx}.upsamplers.0.conv.bias"] = (out_ch,)
    return expected


def _read_safetensors_header(path: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > 100 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header body in {path}")
    header = json.loads(header_bytes.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    result: dict[str, tuple[str, tuple[int, ...]]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict) or "dtype" not in info or "shape" not in info:
            raise ValueError(f"Malformed safetensors entry {name!r} in {path}")
        result[name] = (str(info["dtype"]), tuple(int(s) for s in info["shape"]))
    return result


class SafetensorsStore:
    """Validated read-only loader over one component's safetensors files."""

    def __init__(self, directory: Path, expected: dict[str, tuple[int, ...]]) -> None:
        files = sorted(directory.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files in {directory}")
        self.headers: dict[str, tuple[str, tuple[int, ...]]] = {}
        self._file_for: dict[str, Path] = {}
        for path in files:
            for name, spec in _read_safetensors_header(path).items():
                if name in self.headers:
                    raise ValueError(f"Duplicate tensor {name!r} across shards in {directory}")
                self.headers[name] = spec
                self._file_for[name] = path

        missing = sorted(set(expected) - set(self.headers))
        if missing:
            raise ValueError(f"Missing expected tensors in {directory}: {missing[:8]}")
        unexpected = sorted(set(self.headers) - set(expected))
        if unexpected:
            raise ValueError(f"Unexpected tensors in {directory}: {unexpected[:8]}")
        allowed_dtypes = {"BF16", "F32", "F16"}
        for name, exp_shape in expected.items():
            dtype_str, actual_shape = self.headers[name]
            if dtype_str not in allowed_dtypes:
                raise ValueError(f"Unsupported dtype {dtype_str!r} for tensor {name!r}")
            if actual_shape != exp_shape:
                raise ValueError(
                    f"Shape mismatch for tensor {name!r}: expected {exp_shape}, got {actual_shape}"
                )
        self._handles = {path: safe_open(str(path), framework="numpy") for path in files}

    def read_f32(self, name: str) -> np.ndarray:
        arr = np.asarray(self._handles[self._file_for[name]].get_tensor(name), dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in checkpoint tensor {name!r}")
        return np.ascontiguousarray(arr, dtype=np.float32)
