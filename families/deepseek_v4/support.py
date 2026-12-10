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
    if "model_type" in config:
        mt = config["model_type"]
        if not isinstance(mt, str) or mt.strip().lower() != "deepseek_v4":
            return False
        has_mt = True
    else:
        has_mt = False
    if "architectures" in config:
        archs = config["architectures"]
        if not isinstance(archs, list) or any(not isinstance(a, str) for a in archs):
            return False
    else:
        archs = []
    if not has_mt and archs != ["DeepseekV4ForCausalLM"]:
        return False
    return not archs or archs == ["DeepseekV4ForCausalLM"]


def describe(metadata):
    return _describe(metadata) if matches_identity(metadata.config) else None
