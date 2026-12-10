# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free ownership and task-resolution tests for llama4."""

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_llama4_resolves_to_images_text_to_text():
    family, support = resolve_family(
        ModelMetadata(
            {"model_type": "llama4", "architectures": ["Llama4ForConditionalGeneration"]},
            {},
        )
    )
    assert family == "llama4"
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "bf16"
    assert len(support.variants) == 1
    assert support.variants[0].precision == "bf16"
    assert support.variants[0].quantization is None


def test_llama4_does_not_claim_llama3_causal_lm():
    from families.llama4.support import describe

    assert (
        describe(ModelMetadata({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}, {}))
        is None
    )
