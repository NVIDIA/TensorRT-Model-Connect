# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the official block-FP8 checkpoint without claiming BF16 checkpoints."""

from tensorrt_model_connect.model_support import FamilySupport, Variant

TASKS = ("text_generation", "vision_language_generation")


def describe(metadata):
    config = metadata.config
    quant = config.get("quantization_config")
    text = config.get("text_config")
    if (
        metadata.model_type != "qwen4_moe"
        or metadata.architectures != ("Qwen4MoeForConditionalGeneration",)
        or not isinstance(text, dict)
        or text.get("model_type") != "qwen4_moe_text"
        or not isinstance(quant, dict)
        or quant.get("quant_method") != "fp8"
        or quant.get("activation_scheme") != "dynamic"
        or quant.get("weight_block_size") != [128, 128]
        or quant.get("weight_per_tensor") is not False
        or quant.get("act_per_tensor") is not False
        or quant.get("modules_to_convert") != ["ple.ple_embedding.ngram_embedding"]
    ):
        return None
    return FamilySupport(
        tasks=TASKS,
        default_task="vision_language_generation",
        default_precision="bf16",
        variants=(Variant("bf16", "fp8"),),
    )
