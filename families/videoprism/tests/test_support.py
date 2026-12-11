# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free VideoPrism identity and default Task checks."""

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.videoprism.support import describe


def test_profile_resolves_to_videoprism():
    config = {
        "model_type": "videoprism",
        "architectures": ["VideoPrismClipModel"],
        "dtype": "float32",
        "text_config": {"max_position_embeddings": 64, "vocab_size": 32000},
        "vision_config": {
            "image_size": 288,
            "num_frames": 16,
            "hidden_size": 768,
            "tubelet_size": [1, 18, 18],
        },
    }
    family, support = resolve_family(ModelMetadata(config=config, model_index={}))
    assert family == "videoprism"
    assert support.default_task == "text_video_to_relevance"
    assert support.tasks == ("text_video_to_relevance", "text_image_to_relevance")
    assert support.default_precision == "fp32"
    for changes in (
        {"architectures": ["VideoPrismForVideoClassification"]},
        {"dtype": "float16"},
        {"vision_config": config["vision_config"] | {"num_frames": 8}},
    ):
        assert describe(ModelMetadata(config=config | changes, model_index={})) is None
