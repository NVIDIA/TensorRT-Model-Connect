# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unmasked Data2Vec Vision backbone features."""

from tensorrt_model_connect.model_support import FamilySupport, Variant


def describe(metadata):
    if metadata.model_type != "data2vec-vision":
        return None
    if metadata.architectures != ("Data2VecVisionModel",):
        return None
    return FamilySupport(
        tasks=("image_to_token_features",),
        default_task="image_to_token_features",
        default_precision="fp16",
        variants=(
            Variant(precision="fp16"),
            Variant(precision="fp32"),
            Variant(precision="fp16", quantization="fp8"),
        ),
    )
