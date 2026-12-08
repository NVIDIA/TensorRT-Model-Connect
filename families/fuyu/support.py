# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import family_support

_fuyu = family_support(
    model_types=("fuyu",),
    architectures=("FuyuForCausalLM",),
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="bf16",
)


def describe(metadata):
    text = metadata.config.get("text_config", {})
    if not isinstance(text, dict) or text.get("model_type", "persimmon") != "persimmon":
        return None
    return _fuyu(metadata)
