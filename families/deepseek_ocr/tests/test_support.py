# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ownership of DeepSeek-OCR checkpoints."""

from families.deepseek_ocr.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_supported_model_types_claim_images_text_to_text() -> None:
    for model_type in ("deepseek_ocr", "deepseek_vl_v2", "deepseekocr"):
        support = describe(ModelMetadata(config={"model_type": model_type}, model_index={}))
        assert support is not None, model_type
        assert support.tasks == ("images_text_to_text",)
        assert support.default_task == "images_text_to_text"


def test_unrelated_model_types_are_not_claimed() -> None:
    for model_type in ("llama", "qwen2_vl", "trocr", "lighton_ocr", ""):
        assert describe(ModelMetadata(config={"model_type": model_type}, model_index={})) is None
