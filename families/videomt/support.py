# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity and task ownership for VidEoMT."""

from tensorrt_model_connect.model_support import ModelMetadata, Variant, family_support


_ARCHITECTURE = "VideomtForUniversalSegmentation"
_describe = family_support(
    architectures=(_ARCHITECTURE,),
    tasks=("image_to_semantic_segmentation",),
    default_task="image_to_semantic_segmentation",
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)


def describe(metadata: ModelMetadata):
    if metadata.model_type == "videomt" and metadata.architectures == (_ARCHITECTURE,):
        return _describe(metadata)
    return None
