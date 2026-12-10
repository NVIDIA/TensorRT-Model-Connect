# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata

_SUPPORT = FamilySupport(
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type == "helium" and metadata.config.get("architectures") == [
        "HeliumForCausalLM"
    ]:
        return _SUPPORT
    return None
