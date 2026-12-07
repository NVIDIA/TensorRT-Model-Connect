# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration validation for EdgeTAM checkpoints."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_PIL_BILINEAR = 2
_MAX_INT32 = 2**31 - 1
DEFAULT_MAX_PROMPT_POINTS = 64
TRANSFORMER_LAYER_NORM_EPS = 1e-5
UPSCALE_LAYER_NORM_EPS = 1e-6


@dataclass(frozen=True)
class EdgeTamConfig:
    image_size: int
    patch_size: int
    embedding_grid_size: int
    low_res_mask_size: int
    hidden_size: int
    num_point_embeddings: int
    num_decoder_layers: int
    num_attention_heads: int
    attention_downsample_rate: int
    mlp_dim: int
    num_multimask_outputs: int
    iou_head_depth: int
    iou_head_hidden_dim: int
    fpn_hidden_size: int
    backbone_feature_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    high_res_channels: tuple[int, int]
    rescale_factor: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    point_pad_value: int
    max_prompt_points: int = DEFAULT_MAX_PROMPT_POINTS

    def runtime_metadata(self) -> dict[str, Any]:
        return {
            "image_size": self.image_size,
            "low_res_mask_size": self.low_res_mask_size,
            "num_multimask_outputs": self.num_multimask_outputs,
            "max_prompt_points": self.max_prompt_points,
            "point_pad_value": self.point_pad_value,
            "rescale_factor": self.rescale_factor,
            "image_mean": list(self.image_mean),
            "image_std": list(self.image_std),
        }


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"repeats the key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"edgetam checkpoint is missing {path.name}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except ValueError as error:
        raise ValueError(f"edgetam {path.name} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"edgetam {path.name} must be a JSON object")
    return value


def _require_supported(condition: bool, message: str) -> None:
    if not condition:
        raise NotImplementedError(f"edgetam does not support this checkpoint: {message}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _require_key(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"edgetam {context} is missing {key!r}")
    return mapping[key]


def _require_dict(mapping: dict[str, Any], key: str, context: str) -> dict[str, Any]:
    value = _require_key(mapping, key, context)
    if not isinstance(value, dict):
        raise ValueError(f"edgetam {context}.{key} must be a JSON object")
    return value


def _require_pos_int(mapping: dict[str, Any], key: str, context: str) -> int:
    value = _require_key(mapping, key, context)
    if not _is_int(value) or value <= 0 or value > _MAX_INT32:
        raise ValueError(f"edgetam {context}.{key} must be a positive int32, got {value!r}")
    return value


def _require_int(mapping: dict[str, Any], key: str, context: str) -> int:
    value = _require_key(mapping, key, context)
    if not _is_int(value) or value < -_MAX_INT32 - 1 or value > _MAX_INT32:
        raise ValueError(f"edgetam {context}.{key} must be an int32, got {value!r}")
    return value


def _require_bool(mapping: dict[str, Any], key: str, context: str) -> bool:
    value = _require_key(mapping, key, context)
    if not isinstance(value, bool):
        raise ValueError(f"edgetam {context}.{key} must be a boolean, got {value!r}")
    return value


def _require_float_triple(
    mapping: dict[str, Any], key: str, context: str
) -> tuple[float, float, float]:
    value = _require_key(mapping, key, context)
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"edgetam {context}.{key} must be a 3-element list")
    result: list[float] = []
    for item in value:
        if not _is_finite_number(item):
            raise ValueError(f"edgetam {context}.{key} must contain finite numbers, got {item!r}")
        as_float = float(item)
        if not np.isfinite(np.float32(as_float)):
            raise ValueError(f"edgetam {context}.{key} must fit float32, got {item!r}")
        result.append(as_float)
    return (result[0], result[1], result[2])


_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _validate_normalization(
    rescale_factor: float,
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
) -> None:
    if not (rescale_factor > 0.0) or not math.isfinite(rescale_factor):
        raise ValueError(
            f"edgetam rescale_factor must be finite and positive, got {rescale_factor!r}"
        )
    inv_scale = 1.0 / rescale_factor
    if not math.isfinite(inv_scale) or abs(inv_scale) > _FLOAT32_MAX:
        raise ValueError("edgetam rescale_factor reciprocal does not fit float32")
    factor = np.float32(inv_scale)
    if not np.isfinite(factor) or not (factor > np.float32(0.0)):
        raise ValueError("edgetam rescale_factor reciprocal underflows float32")
    for ch in range(3):
        if abs(image_mean[ch]) > _FLOAT32_MAX or abs(image_std[ch]) > _FLOAT32_MAX:
            raise ValueError("edgetam image_mean/image_std do not fit float32")
        mean_c = np.float32(image_mean[ch])
        std_c = np.float32(image_std[ch])
        if not np.isfinite(mean_c) or not np.isfinite(std_c) or std_c <= np.float32(0.0):
            raise ValueError(
                "edgetam image_mean must be finite and image_std must be positive float32"
            )
        if (
            abs(float(mean_c) * float(factor)) > _FLOAT32_MAX
            or abs(float(std_c) * float(factor)) > _FLOAT32_MAX
        ):
            raise ValueError("edgetam fused normalization parameters overflow float32")
        fused_mean = np.float32(mean_c * factor)
        fused_std = np.float32(std_c * factor)
        if (
            not np.isfinite(fused_mean)
            or not np.isfinite(fused_std)
            or fused_std <= np.float32(0.0)
        ):
            raise ValueError("edgetam fused normalization parameters overflow or underflow float32")
        for sample in (0, 255):
            normalized = np.float32((np.float32(sample) - fused_mean) / fused_std)
            if not np.isfinite(normalized):
                raise ValueError("edgetam uint8 normalization produces non-finite float32 output")
        for sample_f in (0.0, 1.0):
            normalized_f = np.float32((np.float32(sample_f) - mean_c) / std_c)
            if not np.isfinite(normalized_f):
                raise ValueError("edgetam float32 normalization produces non-finite float32 output")


def load_config(model_dir: Path) -> EdgeTamConfig:
    """Load and strictly validate config.json, preprocessor_config.json and processor_config.json."""
    raw = _read_json(model_dir / "config.json")
    pre = _read_json(model_dir / "preprocessor_config.json")
    proc = _read_json(model_dir / "processor_config.json")

    model_type = None
    if "model_type" in raw:
        model_type = raw["model_type"]
        if not isinstance(model_type, str):
            raise ValueError("edgetam config.model_type must be a string")
        _require_supported(
            model_type == "edgetam", f"model_type must be 'edgetam', got {model_type!r}"
        )
    has_edgetam_arch = False
    if "architectures" in raw:
        architectures = raw["architectures"]
        if not isinstance(architectures, list) or not all(
            isinstance(a, str) for a in architectures
        ):
            raise ValueError("edgetam config.architectures must be a list of strings")
        has_edgetam_arch = "EdgeTamModel" in architectures
        _require_supported(
            has_edgetam_arch,
            f"architectures must include 'EdgeTamModel', got {architectures!r}",
        )
    _require_supported(
        model_type == "edgetam" or has_edgetam_arch,
        "config must specify model_type='edgetam' or architectures=['EdgeTamModel']",
    )

    image_size = _require_pos_int(raw, "image_size", "config")
    _require_supported(image_size == 1024, f"only image_size=1024 is supported, got {image_size}")

    prompt_cfg = _require_dict(raw, "prompt_encoder_config", "config")
    prompt_image_size = _require_pos_int(prompt_cfg, "image_size", "prompt_encoder_config")
    _require_supported(
        prompt_image_size == image_size,
        f"prompt_encoder_config.image_size ({prompt_image_size}) != image_size ({image_size})",
    )
    patch_size = _require_pos_int(prompt_cfg, "patch_size", "prompt_encoder_config")
    _require_supported(patch_size == 16, f"only patch_size=16 is supported, got {patch_size}")
    hidden_size = _require_pos_int(prompt_cfg, "hidden_size", "prompt_encoder_config")
    _require_supported(hidden_size == 256, f"only hidden_size=256 is supported, got {hidden_size}")
    num_point_embeddings = _require_pos_int(
        prompt_cfg, "num_point_embeddings", "prompt_encoder_config"
    )
    _require_supported(
        num_point_embeddings == 4,
        f"only num_point_embeddings=4 is supported, got {num_point_embeddings}",
    )
    prompt_ln_eps = _require_key(prompt_cfg, "layer_norm_eps", "prompt_encoder_config")
    if not _is_finite_number(prompt_ln_eps) or float(prompt_ln_eps) <= 0.0:
        raise ValueError("edgetam prompt_encoder_config.layer_norm_eps must be positive and finite")
    _require_supported(
        math.isclose(float(prompt_ln_eps), UPSCALE_LAYER_NORM_EPS, rel_tol=1e-5, abs_tol=1e-9),
        f"only layer_norm_eps=1e-6 is supported, got {prompt_ln_eps!r}",
    )

    decoder_cfg = _require_dict(raw, "mask_decoder_config", "config")
    decoder_hidden = _require_pos_int(decoder_cfg, "hidden_size", "mask_decoder_config")
    _require_supported(
        decoder_hidden == hidden_size,
        f"mask_decoder_config.hidden_size ({decoder_hidden}) != hidden_size ({hidden_size})",
    )
    num_decoder_layers = _require_pos_int(decoder_cfg, "num_hidden_layers", "mask_decoder_config")
    _require_supported(
        num_decoder_layers == 2,
        f"only num_hidden_layers=2 is supported, got {num_decoder_layers}",
    )
    num_attention_heads = _require_pos_int(
        decoder_cfg, "num_attention_heads", "mask_decoder_config"
    )
    _require_supported(
        num_attention_heads == 8,
        f"only num_attention_heads=8 is supported, got {num_attention_heads}",
    )
    attention_downsample_rate = _require_pos_int(
        decoder_cfg, "attention_downsample_rate", "mask_decoder_config"
    )
    _require_supported(
        attention_downsample_rate == 2,
        f"only attention_downsample_rate=2 is supported, got {attention_downsample_rate}",
    )
    mlp_dim = _require_pos_int(decoder_cfg, "mlp_dim", "mask_decoder_config")
    _require_supported(mlp_dim == 2048, f"only mlp_dim=2048 is supported, got {mlp_dim}")
    num_multimask_outputs = _require_pos_int(
        decoder_cfg, "num_multimask_outputs", "mask_decoder_config"
    )
    _require_supported(
        num_multimask_outputs == 3,
        f"only num_multimask_outputs=3 is supported, got {num_multimask_outputs}",
    )
    iou_head_depth = _require_pos_int(decoder_cfg, "iou_head_depth", "mask_decoder_config")
    _require_supported(
        iou_head_depth == 3, f"only iou_head_depth=3 is supported, got {iou_head_depth}"
    )
    iou_head_hidden_dim = _require_pos_int(
        decoder_cfg, "iou_head_hidden_dim", "mask_decoder_config"
    )
    _require_supported(
        iou_head_hidden_dim == 256,
        f"only iou_head_hidden_dim=256 is supported, got {iou_head_hidden_dim}",
    )
    decoder_act = _require_key(decoder_cfg, "hidden_act", "mask_decoder_config")
    _require_supported(
        decoder_act == "gelu", f"only hidden_act='gelu' is supported, got {decoder_act!r}"
    )

    vision_cfg = _require_dict(raw, "vision_config", "config")
    fpn_hidden_size = _require_pos_int(vision_cfg, "fpn_hidden_size", "vision_config")
    _require_supported(
        fpn_hidden_size == hidden_size,
        f"vision_config.fpn_hidden_size ({fpn_hidden_size}) != hidden_size ({hidden_size})",
    )
    num_feature_levels = _require_pos_int(vision_cfg, "num_feature_levels", "vision_config")
    _require_supported(
        num_feature_levels == 3,
        f"only num_feature_levels=3 is supported, got {num_feature_levels}",
    )
    raw_feat_sizes = _require_key(vision_cfg, "backbone_feature_sizes", "vision_config")
    if not isinstance(raw_feat_sizes, list) or len(raw_feat_sizes) != 3:
        raise ValueError("edgetam vision_config.backbone_feature_sizes must contain 3 [H, W] pairs")
    parsed_feat_sizes: list[tuple[int, int]] = []
    for pair in raw_feat_sizes:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not (_is_int(pair[0]) and _is_int(pair[1]))
        ):
            raise ValueError("edgetam backbone_feature_sizes entries must be [int, int]")
        parsed_feat_sizes.append((pair[0], pair[1]))
    expected_feat_sizes = [(256, 256), (128, 128), (64, 64)]
    _require_supported(
        parsed_feat_sizes == expected_feat_sizes,
        f"only backbone_feature_sizes={expected_feat_sizes} is supported, got {parsed_feat_sizes}",
    )

    # Preprocessor checks (Sam2ImageProcessorFast)
    _require_supported(
        _require_bool(pre, "do_resize", "preprocessor_config"), "do_resize must be true"
    )
    _require_supported(
        _require_bool(pre, "do_rescale", "preprocessor_config"), "do_rescale must be true"
    )
    _require_supported(
        _require_bool(pre, "do_normalize", "preprocessor_config"), "do_normalize must be true"
    )
    if "do_pad" in pre and pre["do_pad"] is not None and pre["do_pad"] is not False:
        _require_supported(False, f"do_pad={pre['do_pad']!r} is not supported")
    if (
        "do_center_crop" in pre
        and pre["do_center_crop"] is not None
        and pre["do_center_crop"] is not False
    ):
        _require_supported(False, f"do_center_crop={pre['do_center_crop']!r} is not supported")
    if "do_convert_rgb" in pre and pre["do_convert_rgb"] is not True:
        _require_supported(False, f"do_convert_rgb={pre['do_convert_rgb']!r} is not supported")
    resample = _require_int(pre, "resample", "preprocessor_config")
    _require_supported(
        resample == _PIL_BILINEAR, f"only resample=2 (bilinear) is supported, got {resample}"
    )

    size_obj = _require_dict(pre, "size", "preprocessor_config")
    pre_h = _require_pos_int(size_obj, "height", "preprocessor_config.size")
    pre_w = _require_pos_int(size_obj, "width", "preprocessor_config.size")
    _require_supported(
        pre_h == image_size and pre_w == image_size,
        f"preprocessor_config.size ({pre_h}x{pre_w}) must match image_size ({image_size})",
    )

    mask_size_obj = _require_dict(pre, "mask_size", "preprocessor_config")
    mask_h = _require_pos_int(mask_size_obj, "height", "preprocessor_config.mask_size")
    mask_w = _require_pos_int(mask_size_obj, "width", "preprocessor_config.mask_size")
    _require_supported(
        mask_h == 256 and mask_w == 256,
        f"only mask_size=256x256 is supported, got {mask_h}x{mask_w}",
    )

    raw_rescale = _require_key(pre, "rescale_factor", "preprocessor_config")
    if not _is_finite_number(raw_rescale):
        raise ValueError(
            f"edgetam preprocessor_config.rescale_factor must be finite, got {raw_rescale!r}"
        )
    rescale_factor = float(raw_rescale)
    image_mean = _require_float_triple(pre, "image_mean", "preprocessor_config")
    image_std = _require_float_triple(pre, "image_std", "preprocessor_config")
    _validate_normalization(rescale_factor, image_mean, image_std)

    # Processor checks
    target_size = _require_pos_int(proc, "target_size", "processor_config")
    _require_supported(
        target_size == image_size,
        f"processor_config.target_size ({target_size}) != image_size ({image_size})",
    )
    point_pad_value = _require_int(proc, "point_pad_value", "processor_config")
    _require_supported(
        point_pad_value == -10,
        f"only point_pad_value=-10 is supported, got {point_pad_value}",
    )

    return EdgeTamConfig(
        image_size=image_size,
        patch_size=patch_size,
        embedding_grid_size=image_size // patch_size,
        low_res_mask_size=mask_h,
        hidden_size=hidden_size,
        num_point_embeddings=num_point_embeddings,
        num_decoder_layers=num_decoder_layers,
        num_attention_heads=num_attention_heads,
        attention_downsample_rate=attention_downsample_rate,
        mlp_dim=mlp_dim,
        num_multimask_outputs=num_multimask_outputs,
        iou_head_depth=iou_head_depth,
        iou_head_hidden_dim=iou_head_hidden_dim,
        fpn_hidden_size=fpn_hidden_size,
        backbone_feature_sizes=(
            parsed_feat_sizes[0],
            parsed_feat_sizes[1],
            parsed_feat_sizes[2],
        ),
        high_res_channels=(32, 64),
        rescale_factor=rescale_factor,
        image_mean=image_mean,
        image_std=image_std,
        point_pad_value=point_pad_value,
    )
