# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration resolution and validation for OmDet-Turbo."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_IMAGE_SIZE = 640
DEFAULT_SCORE_THRESHOLD = 0.3
DEFAULT_NMS_THRESHOLD = 0.5
DEFAULT_MAX_CLASSES = 256
DEFAULT_MAX_TEXT_BATCH = 64
MAX_TEXT_LEN = 4096
MAX_VOCAB_SIZE = 1 << 20
MAX_TOKENIZER_BYTES = 8 * 1024 * 1024
MAX_VOCAB_TOKEN_BYTES = 2 * 8192
MAX_TOPK_QUERIES = 3840

_BACKBONE_STRIDES = (4, 8, 16, 32)
_FP32_MAX = float(np.finfo(np.float32).max)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object while rejecting duplicate keys."""

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate OmDet-Turbo JSON key: {key}")
            result[key] = value
        return result

    payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(payload, dict):
        raise ValueError(f"OmDet-Turbo JSON must be an object: {path.name}")
    return payload


def _positive_int(value: Any, label: str) -> int:
    if type(value) is not int or not (0 < value <= 2**31 - 1):
        raise ValueError(f"{label} must be a positive 32-bit integer")
    return value


def _non_negative_int(value: Any, label: str) -> int:
    if type(value) is not int or not (0 <= value <= 2**31 - 1):
        raise ValueError(f"{label} must be a non-negative 32-bit integer")
    return value


def _positive_ints(values: Any, label: str) -> list[int]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} must be a non-empty list of positive integers")
    return [_positive_int(item, label) for item in values]


def _positive_float(value: Any, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{label} must be a positive finite number")
    if float(value) > _FP32_MAX:
        raise ValueError(f"{label} exceeds FP32 range")
    if float(np.float32(value)) <= 0.0:
        raise ValueError(f"{label} underflows to zero in FP32")
    return float(value)


def _bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{label} must be a boolean")
    return value


def _triple(values: Any, label: str) -> list[float]:
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"{label} must have three entries")
    result: list[float] = []
    for item in values:
        if type(item) not in (int, float) or not math.isfinite(item) or abs(float(item)) > _FP32_MAX:
            raise ValueError(f"{label} must contain finite FP32-range numbers")
        result.append(float(item))
    return result


def feature_shapes(image_size: int, out_indices: list[int]) -> list[tuple[int, int]]:
    """Spatial (H, W) shapes of the selected Swin pyramid stages."""
    return [(image_size // _BACKBONE_STRIDES[idx], image_size // _BACKBONE_STRIDES[idx]) for idx in out_indices]


def resolve(model_dir: str | Path, *, image_size: int) -> dict[str, Any]:
    """Validate config.json and preprocessor_config.json and return resolved parameters."""
    root = Path(model_dir)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing OmDet-Turbo config.json: {config_path}")
    raw = read_json(config_path)

    if raw.get("model_type") != "omdet-turbo":
        raise ValueError("Expected model_type='omdet-turbo'")
    architectures = raw.get("architectures")
    if architectures is not None:
        if not isinstance(architectures, list) or "OmDetTurboForObjectDetection" not in architectures:
            raise ValueError("Expected OmDetTurboForObjectDetection in architectures")

    if "use_timm_backbone" in raw and _bool(raw["use_timm_backbone"], "use_timm_backbone") is not True:
        raise NotImplementedError("omdet_turbo supports only timm Swin backbones")
    if "apply_layernorm_after_vision_backbone" in raw:
        if _bool(raw["apply_layernorm_after_vision_backbone"], "apply_layernorm_after_vision_backbone") is not True:
            raise NotImplementedError("omdet_turbo requires apply_layernorm_after_vision_backbone=True")
    if "learn_initial_query" in raw and _bool(raw["learn_initial_query"], "learn_initial_query") is not False:
        raise NotImplementedError("omdet_turbo supports only learn_initial_query=False")
    if raw.get("eval_size") is not None:
        raise NotImplementedError("omdet_turbo does not support non-null eval_size")

    depths = _positive_ints(raw.get("backbone_depths", [2, 2, 6, 2]), "backbone_depths")
    num_heads = _positive_ints(raw.get("backbone_num_heads", [3, 6, 12, 24]), "backbone_num_heads")
    embed_dim = _positive_int(raw.get("backbone_embed_dim", 96), "backbone_embed_dim")
    window_size = _positive_int(raw.get("backbone_window_size", 7), "backbone_window_size")
    out_indices = _positive_ints(raw.get("backbone_out_indices", [1, 2, 3]), "backbone_out_indices")
    if len(depths) != 4 or len(num_heads) != 4:
        raise ValueError("omdet_turbo expects a four-stage Swin backbone")
    if out_indices != [1, 2, 3]:
        raise NotImplementedError("omdet_turbo supports only backbone_out_indices=[1, 2, 3]")
    for stage, heads in enumerate(num_heads):
        stage_dim = embed_dim * (2**stage)
        if stage_dim % heads != 0:
            raise ValueError(f"Swin stage {stage} dim {stage_dim} is not divisible by {heads} heads")

    cfg_image_size = _positive_int(raw.get("image_size", DEFAULT_IMAGE_SIZE), "image_size")
    if cfg_image_size != image_size:
        raise ValueError(
            f"Requested image_size ({image_size}) disagrees with config.json image_size ({cfg_image_size})"
        )
    bb_image_size = _positive_int(
        raw.get("backbone_image_size", DEFAULT_IMAGE_SIZE), "backbone_image_size"
    )
    if bb_image_size != image_size:
        raise ValueError(
            f"Requested image_size ({image_size}) disagrees with backbone_image_size ({bb_image_size})"
        )

    backbone_kwargs = raw.get("backbone_kwargs")
    if backbone_kwargs is not None:
        if not isinstance(backbone_kwargs, dict):
            raise ValueError("backbone_kwargs must be a JSON object")
        if "always_partition" in backbone_kwargs:
            if _bool(backbone_kwargs["always_partition"], "backbone_kwargs.always_partition") is not True:
                raise NotImplementedError("omdet_turbo requires always_partition=True")
        kw_img_size = _positive_int(
            backbone_kwargs.get("img_size", DEFAULT_IMAGE_SIZE), "backbone_kwargs.img_size"
        )
        if kw_img_size != image_size:
            raise ValueError(
                f"Requested image_size ({image_size}) disagrees with backbone_kwargs.img_size ({kw_img_size})"
            )
        if "out_indices" in backbone_kwargs:
            kw_out = _positive_ints(backbone_kwargs["out_indices"], "backbone_kwargs.out_indices")
            if kw_out != out_indices:
                raise ValueError("backbone_kwargs.out_indices disagrees with backbone_out_indices")

    encoder_in_channels = _positive_ints(raw.get("encoder_in_channels", [192, 384, 768]), "encoder_in_channels")
    expected_channels = [embed_dim * (2**idx) for idx in out_indices]
    if encoder_in_channels != expected_channels:
        raise ValueError(
            f"encoder_in_channels {encoder_in_channels} disagrees with Swin stage dims {expected_channels}"
        )

    num_feature_levels = _positive_int(raw.get("num_feature_levels", 3), "num_feature_levels")
    if num_feature_levels != len(out_indices):
        raise ValueError("num_feature_levels must match len(backbone_out_indices)")

    d_model = _positive_int(raw.get("d_model", raw.get("encoder_hidden_dim", 256)), "d_model")
    if "encoder_hidden_dim" in raw and _positive_int(raw["encoder_hidden_dim"], "encoder_hidden_dim") != d_model:
        raise ValueError("encoder_hidden_dim must match d_model")
    decoder_hidden_dim = _positive_int(raw.get("decoder_hidden_dim", d_model), "decoder_hidden_dim")
    if decoder_hidden_dim != d_model:
        raise ValueError("decoder_hidden_dim must match d_model")
    if d_model % 4 != 0:
        raise ValueError("d_model must be divisible by 4 for 2D sine-cosine position embeddings")

    vision_features_channels = _positive_ints(
        raw.get("vision_features_channels", [d_model] * num_feature_levels), "vision_features_channels"
    )
    if vision_features_channels != [d_model] * num_feature_levels:
        raise ValueError("vision_features_channels must equal [d_model] * num_feature_levels")

    encoder_attention_heads = _positive_int(raw.get("encoder_attention_heads", 8), "encoder_attention_heads")
    decoder_num_heads = _positive_int(raw.get("decoder_num_heads", 8), "decoder_num_heads")
    if d_model % encoder_attention_heads != 0 or d_model % decoder_num_heads != 0:
        raise ValueError("d_model must be divisible by encoder and decoder head counts")

    encoder_layers = _positive_int(raw.get("encoder_layers", 1), "encoder_layers")
    encoder_dim_feedforward = _positive_int(raw.get("encoder_dim_feedforward", 2048), "encoder_dim_feedforward")
    encoder_projection_indices_raw = raw.get("encoder_projection_indices", [2])
    if not isinstance(encoder_projection_indices_raw, list) or not encoder_projection_indices_raw:
        raise ValueError("encoder_projection_indices must be a non-empty list")
    encoder_projection_indices = [
        _non_negative_int(v, "encoder_projection_indices") for v in encoder_projection_indices_raw
    ]
    if any(idx >= num_feature_levels for idx in encoder_projection_indices):
        raise ValueError("encoder_projection_indices contains out-of-range level index")

    hidden_expansion = _positive_int(raw.get("hidden_expansion", 1), "hidden_expansion")
    if hidden_expansion != 1:
        raise NotImplementedError("omdet_turbo supports only hidden_expansion=1")

    for act_key, expected_act in (
        ("conv_norm_activation", "gelu"),
        ("csp_activation", "silu"),
        ("encoder_feedforward_activation", "relu"),
        ("decoder_activation", "relu"),
    ):
        actual_act = raw.get(act_key, expected_act)
        if actual_act != expected_act:
            raise NotImplementedError(f"omdet_turbo supports only {act_key}={expected_act!r}, got {actual_act!r}")

    class_distance_type = raw.get("class_distance_type", "cosine")
    if class_distance_type not in {"cosine", "dot"}:
        raise ValueError(f"Unsupported class_distance_type: {class_distance_type!r}")

    decoder_num_layers = _positive_int(raw.get("decoder_num_layers", 6), "decoder_num_layers")
    decoder_dim_feedforward = _positive_int(raw.get("decoder_dim_feedforward", 2048), "decoder_dim_feedforward")
    decoder_num_points = _positive_int(raw.get("decoder_num_points", 4), "decoder_num_points")
    num_queries = _positive_int(raw.get("num_queries", 900), "num_queries")
    if num_queries > MAX_TOPK_QUERIES:
        raise ValueError(f"num_queries ({num_queries}) must not exceed {MAX_TOPK_QUERIES} (TensorRT TopK limit)")
    class_embed_dim = _positive_int(raw.get("class_embed_dim", 512), "class_embed_dim")
    task_encoder_hidden_dim = _positive_int(raw.get("task_encoder_hidden_dim", 1024), "task_encoder_hidden_dim")
    text_proj_in = _positive_int(raw.get("text_projection_in_dim", 512), "text_projection_in_dim")
    text_proj_out = _positive_int(raw.get("text_projection_out_dim", 512), "text_projection_out_dim")
    if text_proj_out != class_embed_dim:
        raise ValueError("text_projection_out_dim must equal class_embed_dim")

    layer_norm_eps = _positive_float(raw.get("layer_norm_eps", 1e-5), "layer_norm_eps")
    batch_norm_eps = _positive_float(raw.get("batch_norm_eps", 1e-5), "batch_norm_eps")
    pos_temperature = _positive_float(
        raw.get("positional_encoding_temperature", 10000), "positional_encoding_temperature"
    )

    text_raw = raw.get("text_config")
    if text_raw is None:
        text_raw = {}
    elif not isinstance(text_raw, dict):
        raise ValueError("text_config must be a JSON object")
    if text_raw.get("model_type", "clip_text_model") != "clip_text_model":
        raise NotImplementedError("omdet_turbo supports only clip_text_model text_config")
    text_hidden_size = _positive_int(text_raw.get("hidden_size", 512), "text_config.hidden_size")
    text_intermediate_size = _positive_int(text_raw.get("intermediate_size", 2048), "text_config.intermediate_size")
    text_num_layers = _positive_int(text_raw.get("num_hidden_layers", 12), "text_config.num_hidden_layers")
    text_num_heads = _positive_int(text_raw.get("num_attention_heads", 8), "text_config.num_attention_heads")
    text_vocab_size = _positive_int(text_raw.get("vocab_size", 49408), "text_config.vocab_size")
    text_max_pos = _positive_int(text_raw.get("max_position_embeddings", 77), "text_config.max_position_embeddings")
    text_eps = _positive_float(text_raw.get("layer_norm_eps", 1e-5), "text_config.layer_norm_eps")
    text_act = text_raw.get("hidden_act", "quick_gelu")
    if text_act != "quick_gelu":
        raise NotImplementedError(f"omdet_turbo supports only CLIP quick_gelu, got {text_act!r}")
    if text_hidden_size % text_num_heads != 0:
        raise ValueError("text_config.hidden_size must be divisible by num_attention_heads")
    if text_hidden_size != text_proj_in:
        raise ValueError("text_config.hidden_size must match text_projection_in_dim")
    if text_hidden_size != class_embed_dim:
        raise ValueError(
            f"text_config.hidden_size ({text_hidden_size}) must match class_embed_dim ({class_embed_dim}) "
            "because unprojected task states feed decoder.task_encoder"
        )
    if text_vocab_size > MAX_VOCAB_SIZE:
        raise ValueError(f"text_config.vocab_size ({text_vocab_size}) exceeds runtime limit ({MAX_VOCAB_SIZE})")
    if text_max_pos < 2 or text_max_pos > MAX_TEXT_LEN:
        raise ValueError(
            f"text_config.max_position_embeddings ({text_max_pos}) must be in [2, {MAX_TEXT_LEN}]"
        )

    image_mean = [123.675, 116.28, 103.53]
    image_std = [58.395, 57.12, 57.375]
    pixel_scale = 255.0
    preprocessor_path = root / "preprocessor_config.json"
    if preprocessor_path.is_file():
        pre = read_json(preprocessor_path)
        if _bool(pre.get("do_normalize", True), "do_normalize") is not True:
            raise NotImplementedError("omdet_turbo requires do_normalize=True")
        if _bool(pre.get("do_pad", False), "do_pad") is not False:
            raise NotImplementedError("omdet_turbo requires do_pad=False")
        if _bool(pre.get("do_resize", True), "do_resize") is not True:
            raise NotImplementedError("omdet_turbo requires do_resize=True")
        pre_size = pre.get("size", {"height": DEFAULT_IMAGE_SIZE, "width": DEFAULT_IMAGE_SIZE})
        if not isinstance(pre_size, dict) or "height" not in pre_size or "width" not in pre_size:
            raise ValueError("preprocessor_config.json size must contain height and width")
        pre_h = _positive_int(pre_size["height"], "size.height")
        pre_w = _positive_int(pre_size["width"], "size.width")
        if pre_h != image_size or pre_w != image_size:
            raise ValueError(
                f"Requested image_size ({image_size}) disagrees with preprocessor size ({pre_h}x{pre_w})"
            )
        resample = _non_negative_int(pre.get("resample", 2), "resample")
        if resample != 2:
            raise NotImplementedError(f"omdet_turbo supports only bilinear resample=2, got {resample}")
        do_rescale = _bool(pre.get("do_rescale", False), "do_rescale")
        if do_rescale:
            rescale_factor = _positive_float(pre.get("rescale_factor", 1.0 / 255.0), "rescale_factor")
            pixel_scale = 255.0 * rescale_factor
        else:
            pixel_scale = 255.0
        image_mean = _triple(pre.get("image_mean", image_mean), "image_mean")
        image_std = _triple(pre.get("image_std", image_std), "image_std")

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        means_f32 = np.asarray(image_mean, dtype=np.float32)
        stds_f32 = np.asarray(image_std, dtype=np.float32)
        scale_f32 = np.float32(pixel_scale)
        lo_f32 = (np.float32(0.0) * scale_f32 - means_f32) / stds_f32
        hi_f32 = (np.float32(1.0) * scale_f32 - means_f32) / stds_f32
    if not (
        np.isfinite(scale_f32)
        and float(scale_f32) > 0.0
        and np.isfinite(means_f32).all()
        and np.isfinite(stds_f32).all()
        and (stds_f32 > 0.0).all()
        and np.isfinite(lo_f32).all()
        and np.isfinite(hi_f32).all()
    ):
        raise ValueError("OmDet-Turbo image normalization parameters must be finite in FP32")

    shapes = feature_shapes(image_size, out_indices)
    if sum(h * w for h, w in shapes) < num_queries:
        raise ValueError("OmDet-Turbo image_size produces fewer feature tokens than num_queries")

    return {
        "image_size": int(image_size),
        "shapes": shapes,
        "swin": {
            "patch_size": 4,
            "embed_dim": embed_dim,
            "depths": depths,
            "num_heads": num_heads,
            "window_size": window_size,
            "out_indices": out_indices,
        },
        "d_model": d_model,
        "num_feature_levels": num_feature_levels,
        "encoder_in_channels": encoder_in_channels,
        "encoder_layers": encoder_layers,
        "encoder_attention_heads": encoder_attention_heads,
        "encoder_dim_feedforward": encoder_dim_feedforward,
        "encoder_projection_indices": encoder_projection_indices,
        "positional_encoding_temperature": pos_temperature,
        "decoder_num_layers": decoder_num_layers,
        "decoder_num_heads": decoder_num_heads,
        "decoder_dim_feedforward": decoder_dim_feedforward,
        "decoder_num_points": decoder_num_points,
        "num_queries": num_queries,
        "class_embed_dim": class_embed_dim,
        "class_distance_type": class_distance_type,
        "task_encoder_hidden_dim": task_encoder_hidden_dim,
        "text_projection_in_dim": text_proj_in,
        "text_projection_out_dim": text_proj_out,
        "layer_norm_eps": layer_norm_eps,
        "batch_norm_eps": batch_norm_eps,
        "text": {
            "vocab_size": text_vocab_size,
            "hidden_size": text_hidden_size,
            "intermediate_size": text_intermediate_size,
            "num_hidden_layers": text_num_layers,
            "num_attention_heads": text_num_heads,
            "max_position_embeddings": text_max_pos,
            "layer_norm_eps": text_eps,
        },
        "image_mean": image_mean,
        "image_std": image_std,
        "pixel_scale": float(pixel_scale),
        "max_classes": DEFAULT_MAX_CLASSES,
        "max_text_batch": DEFAULT_MAX_TEXT_BATCH,
    }
