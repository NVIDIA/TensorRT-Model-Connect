# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import family_support

_support = family_support(
    model_types=("pixtral",), tasks=("images_text_to_text",),
    default_task="images_text_to_text", default_precision="fp16",
)


def describe(metadata):
    quantization = metadata.config.get("quantization", {})
    if not isinstance(quantization, dict) or (
        quantization.get("bits") != 4 or quantization.get("group_size") != 64
    ):
        return None
    return _support(metadata)
