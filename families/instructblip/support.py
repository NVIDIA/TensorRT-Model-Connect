# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import family_support

_describe = family_support(model_types=("instructblip",), tasks=("vision_language_generation",),
    default_task="vision_language_generation", default_precision="fp32")


def describe(metadata):
    if metadata.model_type != "instructblip":
        return None
    text = metadata.config.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != "t5":
        return None
    return _describe(metadata)
