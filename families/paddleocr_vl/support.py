# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import FamilySupport, Variant


def describe(metadata):
    if (
        metadata.model_type == "paddleocr_vl"
        and "PaddleOCRVLForConditionalGeneration" in metadata.architectures
    ):
        return FamilySupport(
            tasks=("images_text_to_text",),
            default_task="images_text_to_text",
            default_precision="fp16",
            variants=(
                Variant(precision="fp16"),
                Variant(precision="fp32"),
                Variant(precision="fp16", quantization="fp8"),
            ),
        )
    return None
