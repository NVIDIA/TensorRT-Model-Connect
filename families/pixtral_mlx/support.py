# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import family_support

_support = family_support(
    model_types=("pixtral",), tasks=("images_text_to_text",),
    default_task="images_text_to_text", default_precision="fp16",
)


def is_published_checkpoint(config):
    return config.get("model_type") == "pixtral" and config.get("quantization") == {
        "bits": 4,
        "group_size": 64,
    }


def describe(metadata):
    if not is_published_checkpoint(metadata.config):
        return None
    return _support(metadata)
