# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AFMoE checkpoint identity and bundle task."""

from tensorrt_model_connect.model_support import family_support


_describe = family_support(
    model_types=("afmoe",),
    architectures=("AfmoeForCausalLM",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
)


def matches_identity(config: dict) -> bool:
    architecture = ["AfmoeForCausalLM"]
    if "model_type" not in config:
        return config.get("architectures") == architecture
    return (
        config["model_type"] == "afmoe"
        and config.get("architectures", architecture) == architecture
    )


def describe(metadata):
    return _describe(metadata) if matches_identity(metadata.config) else None
