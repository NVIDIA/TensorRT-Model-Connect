# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OneVision support is independent of the LLaVA 1.5 checkpoint owner."""

from tensorrt_model_connect.model_support import ModelMetadata

from families.llava_onevision.support import describe


def test_onevision_resolves_both_media_tasks():
    support = describe(ModelMetadata(config={
        "model_type": "llava_onevision",
        "architectures": ["LlavaOnevisionForConditionalGeneration"],
    }, model_index={}))
    assert support is not None
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp16"
    assert set(support.tasks) == {"images_text_to_text", "video_text_to_text"}


def test_onevision_does_not_claim_original_llava():
    support = describe(ModelMetadata(config={
        "model_type": "llava", "architectures": ["LlavaForConditionalGeneration"],
    }, model_index={}))
    assert support is None
