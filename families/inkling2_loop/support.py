# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned discovery for Inkling 2 Loop vision-language checkpoints."""

from tensorrt_model_connect.model_support import (
    FamilySupport,
    ModelMetadata,
    Variant,
    family_support,
)

TASKS = ("images_text_to_text", "text_continuation")

_describe_bf16 = family_support(
    model_types=("inkling2_loop",),
    architectures=("Inkling2LoopForConditionalGeneration",),
    tasks=TASKS,
    default_task="images_text_to_text",
    default_precision="bf16",
    variants=(Variant(precision="bf16"),),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.config.get("model_type") != "inkling2_loop":
        return None
    qc = metadata.config.get("quantization_config")
    if qc is not None:
        if not (
            isinstance(qc, dict)
            and qc.get("quant_method") == "modelopt"
            and qc.get("quant_algo") == "NVFP4"
        ):
            return None
    text_cfg = metadata.config.get("text_config")
    vision_cfg = metadata.config.get("vision_config")
    if not isinstance(text_cfg, dict) or text_cfg.get("model_type") != "inkling2_loop_text":
        return None
    if not isinstance(vision_cfg, dict) or vision_cfg.get("model_type") != "inkling2_vision":
        return None
    return _describe_bf16(metadata)
