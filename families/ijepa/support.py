# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task ownership for Transformers I-JEPA feature extractors."""

from tensorrt_model_connect.model_support import ModelMetadata, Variant, family_support

_ijepa_features = family_support(
    model_types=("ijepa",),
    architectures=("IJepaModel",),
    tasks=(
        "image_to_token_and_pooled_features",
        "image_to_token_features",
        "image_to_pooled_features",
    ),
    default_task="image_to_token_and_pooled_features",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def describe(metadata: ModelMetadata):
    if metadata.architectures and any(arch != "IJepaModel" for arch in metadata.architectures):
        return None
    if metadata.model_type == "ijepa":
        return _ijepa_features(metadata)
    if not metadata.model_type and metadata.architectures:
        return _ijepa_features(metadata)
    return None
