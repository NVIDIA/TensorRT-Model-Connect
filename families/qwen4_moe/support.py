# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned discovery for Qwen4-MoE multimodal checkpoints."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant, family_support

TASKS = ("images_text_to_text", "video_text_to_text", "text_continuation")

_describe_unquantized = family_support(
    model_types=("qwen4_moe",),
    architectures=("Qwen4MoeForConditionalGeneration",),
    tasks=TASKS,
    default_task="images_text_to_text",
    default_precision="bf16",
    variants=(Variant(precision="bf16"), Variant(precision="fp16")),
)


def is_mixed_checkpoint(raw):
    """Recognize only the published W4A4 expert and FP8 lexical-table mapping."""
    quant, text = raw.get("quantization_config"), raw.get("text_config")
    if not isinstance(quant, dict) or not isinstance(text, dict):
        return False
    if quant.get("quant_method") != "modelopt" or quant.get("quant_algo") != "MIXED_PRECISION":
        return False
    layers = text.get("num_hidden_layers")
    ple = text.get("ple_layer_ids")
    if not isinstance(layers, int) or not 1 <= layers <= 1024 or not isinstance(ple, list) or len(ple) != 1:
        return False
    if type(ple[0]) is not int or not 1 <= ple[0] <= layers:
        return False
    expected = {
        f"model.language_model.layers.{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
        for i in range(layers)
    }
    expected[f"model.language_model.layers.{ple[0] - 1}.ple.ple_embedding.ngram_embedding"] = {"quant_algo": "FP8"}
    return quant.get("quantized_layers") == expected


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    base = _describe_unquantized(metadata)
    if base is None or metadata.config.get("quantization_config") is None:
        return base
    if not is_mixed_checkpoint(metadata.config):
        return None
    return FamilySupport(
        tasks=TASKS, default_task="images_text_to_text", default_precision="fp16",
        variants=(Variant("fp16", "nvfp4"),),
    )
