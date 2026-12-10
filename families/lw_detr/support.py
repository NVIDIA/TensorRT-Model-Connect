# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for LW-DETR."""

from tensorrt_model_connect.model_support import FamilySupport, Variant

_SUPPORT = FamilySupport(
    tasks=("image_to_boxes",),
    default_task="image_to_boxes",
    default_precision="fp32",
    variants=(Variant("fp32"),),
)

SUPPORTED_ACTIVATIONS = frozenset({"relu", "silu", "gelu"})
SUPPORTED_SCALE_FACTORS = frozenset({0.5, 1.0, 2.0})


def _is_int(value):
    return type(value) is int


def _is_number(value):
    return type(value) in (int, float) and value == value and value not in (
        float("inf"),
        float("-inf"),
    )


def _supports_backbone_config(backbone):
    if not isinstance(backbone, dict):
        return False
    if backbone.get("model_type") != "lw_detr_vit":
        return False
    channels = backbone.get("num_channels", 3)
    hidden_act = backbone.get("hidden_act", "gelu")
    qkv_bias = backbone.get("qkv_bias", True)
    use_abs_pos = backbone.get("use_absolute_position_embeddings", True)
    num_windows = backbone.get("num_windows", 16)
    if (
        not _is_int(channels)
        or channels != 3
        or not isinstance(hidden_act, str)
        or hidden_act not in SUPPORTED_ACTIVATIONS
        or type(qkv_bias) is not bool
        or type(use_abs_pos) is not bool
        or not _is_int(num_windows)
        or not 1 <= num_windows <= 1048576
    ):
        return False
    side = int(round(num_windows**0.5))
    return side * side == num_windows


def supports_config(config):
    if not isinstance(config, dict):
        return False
    if (
        config.get("model_type") != "lw_detr"
        or config.get("architectures") != ["LwDetrForObjectDetection"]
        or config.get("use_timm_backbone", False) is not False
        or config.get("use_pretrained_backbone", False) is not False
        or config.get("backbone") is not None
        or config.get("backbone_kwargs") is not None
    ):
        return False

    backbone = config.get("backbone_config")
    if backbone is not None and not _supports_backbone_config(backbone):
        return False

    scale_factors = config.get("projector_scale_factors", [])
    if (
        not isinstance(scale_factors, list)
        or not scale_factors
        or not all(_is_number(scale) and float(scale) in SUPPORTED_SCALE_FACTORS for scale in scale_factors)
    ):
        return False

    act = config.get("activation_function", "silu")
    dec_act = config.get("decoder_activation_function", "relu")
    return (
        isinstance(act, str)
        and act in SUPPORTED_ACTIVATIONS
        and isinstance(dec_act, str)
        and dec_act in SUPPORTED_ACTIVATIONS
        and type(config.get("attention_bias", True)) is bool
    )


def describe(metadata):
    return _SUPPORT if supports_config(metadata.config) else None
