# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for Conditional DETR."""

from tensorrt_model_connect.model_support import FamilySupport, Variant

_SUPPORT = FamilySupport(
    tasks=("image_to_boxes",),
    default_task="image_to_boxes",
    default_precision="fp16",
    variants=(Variant("fp16"), Variant("fp32"), Variant("fp16", quantization="fp8")),
)


def _resnet50_options(options):
    if not isinstance(options, dict) or options.keys() - {
        "in_chans",
        "out_indices",
        "output_stride",
    }:
        return False
    channels = options.get("in_chans", 3)
    stride = options.get("output_stride", 32)
    indices = options.get("out_indices", [1, 2, 3, 4])
    return (
        type(channels) is int
        and channels == 3
        and type(stride) is int
        and stride == 32
        and isinstance(indices, list)
        and all(type(index) is int for index in indices)
        and indices == [1, 2, 3, 4]
    )


def supports_config(config):
    channels = config.get("num_channels", 3)
    return (
        config.get("model_type") == "conditional_detr"
        and config.get("architectures") == ["ConditionalDetrForObjectDetection"]
        and config.get("use_timm_backbone") is True
        and config.get("backbone") == "resnet50"
        and config.get("backbone_config") is None
        and type(channels) is int
        and channels == 3
        and _resnet50_options(config.get("backbone_kwargs", {}))
        and config.get("position_embedding_type", "sine") == "sine"
        and config.get("activation_function", "relu") == "relu"
        and config.get("dilation", False) is False
        and config.get("auxiliary_loss", False) is False
    )


def describe(metadata):
    return _SUPPORT if supports_config(metadata.config) else None
