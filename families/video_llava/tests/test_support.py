# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Video-LLaVA checkpoint ownership tests (dependency-free)."""

from tensorrt_model_connect.model_support import ModelMetadata

from families.video_llava.support import describe


def test_video_llava_claims_matching_checkpoint():
    support = describe(
        ModelMetadata(
            config={
                "model_type": "video_llava",
                "architectures": ["VideoLlavaForConditionalGeneration"],
            },
            model_index={},
        )
    )
    assert support is not None
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "bf16"
    assert set(support.tasks) == {
        "images_text_to_text",
        "video_text_to_text",
        "image_video_text_to_text",
    }


def test_video_llava_does_not_claim_sibling_llava_architectures():
    for model_type, arch in (
        ("llava", "LlavaForConditionalGeneration"),
        ("llava_next", "LlavaNextForConditionalGeneration"),
        ("llava_onevision", "LlavaOnevisionForConditionalGeneration"),
        ("llava_next_video", "LlavaNextVideoForConditionalGeneration"),
    ):
        support = describe(
            ModelMetadata(
                config={"model_type": model_type, "architectures": [arch]},
                model_index={},
            )
        )
        assert support is None
