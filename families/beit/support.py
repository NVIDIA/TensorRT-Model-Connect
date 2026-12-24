# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, Variant, family_support

_classification = family_support(
    model_types=("beit",),
    architectures=("BeitForImageClassification",),
    tasks=("image_to_class_scores",),
    default_task="image_to_class_scores",
    # fp16 is faster than fp32 on B200 and B300 and passes its own E2E case;
    # --precision fp32 still builds the float32 graph.
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def describe(metadata: ModelMetadata):
    if metadata.model_type == "beit" and "BeitForImageClassification" in metadata.architectures:
        return _classification(metadata)
    return None
