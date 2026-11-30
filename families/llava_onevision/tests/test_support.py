# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OneVision support is independent of the LLaVA 1.5 checkpoint owner."""

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_onevision_resolves_both_media_tasks():
    family, support = resolve_family(ModelMetadata(config={
        "model_type": "llava_onevision",
        "architectures": ["LlavaOnevisionForConditionalGeneration"],
    }, model_index={}))
    assert family == "llava_onevision"
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp16"
    assert set(support.tasks) == {"images_text_to_text", "video_text_to_text"}


def test_original_llava_keeps_its_own_family():
    family, _ = resolve_family(ModelMetadata(config={
        "model_type": "llava", "architectures": ["LlavaForConditionalGeneration"],
    }, model_index={}))
    assert family == "llava"
