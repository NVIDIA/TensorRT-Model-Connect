# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4 checkpoint identity and bundle task."""

from tensorrt_model_connect.model_support import family_support

_describe = family_support(
    model_types=("deepseek_v4",),
    architectures=("DeepseekV4ForCausalLM",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
)


def matches_identity(config: dict) -> bool:
    architecture = ["DeepseekV4ForCausalLM"]
    if "model_type" not in config:
        return config.get("architectures") == architecture
    return (
        config["model_type"] == "deepseek_v4"
        and config.get("architectures", architecture) == architecture
    )


def describe(metadata):
    return _describe(metadata) if matches_identity(metadata.config) else None
