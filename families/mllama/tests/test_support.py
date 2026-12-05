# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mllama checkpoints have exactly one owner."""

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

LLAMA_3_2_11B_VISION = {
    "architectures": ["MllamaForConditionalGeneration"],
    "model_type": "mllama",
    "text_config": {"model_type": "mllama_text_model"},
    "vision_config": {"model_type": "mllama_vision_model"},
}


def test_mllama_resolves_to_its_family():
    name, support = resolve_family(ModelMetadata(config=LLAMA_3_2_11B_VISION, model_index={}))
    assert name == "mllama"
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "bf16"
