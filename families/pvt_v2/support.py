# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

_SIZE = 224
_CLASSES = 1000
_FP32_EPSILON = 1e-6
_WIDTHS = (32, 64, 160, 256)
_HEADS = (1, 2, 5, 8)
_REDUCTIONS = (8, 4, 2, 1)
_MLP_RATIOS = (8, 8, 4, 4)
_PATCHES = (7, 3, 3, 3)
_STRIDES = (4, 2, 2, 2)


def validate_topology(config):
    expected = {
        "model_type": "pvt_v2",
        "architectures": ["PvtV2ForImageClassification"],
        "num_encoder_blocks": 4,
        "depths": [2, 2, 2, 2],
        "hidden_sizes": list(_WIDTHS),
        "num_attention_heads": list(_HEADS),
        "sr_ratios": list(_REDUCTIONS),
        "mlp_ratios": list(_MLP_RATIOS),
        "patch_sizes": list(_PATCHES),
        "strides": list(_STRIDES),
        "num_channels": 3,
        "qkv_bias": True,
        "hidden_act": "gelu",
        "linear_attention": False,
        "layer_norm_eps": _FP32_EPSILON,
    }
    for field, required in expected.items():
        value = config.get(field) if field in {"model_type", "architectures"} else config.get(field, required)
        if type(value) is not type(required) or value != required or (
            isinstance(required, list) and any(type(got) is not type(want) for got, want in zip(value, required))
        ):
            raise ValueError(f"PVTv2-B0 requires {field}={required!r}")

_support = family_support(
    model_types=("pvt_v2",),
    tasks=("image_to_class_scores",),
    default_task="image_to_class_scores",
    default_precision="fp32",
    variants=(Variant(precision="fp32"), Variant(precision="fp16"), Variant(precision="bf16")),
)


def describe(metadata):
    if metadata.model_type != "pvt_v2" or "PvtV2ForImageClassification" not in metadata.architectures:
        return None
    try:
        validate_topology(metadata.config)
    except ValueError:
        return None
    return _support(metadata)
