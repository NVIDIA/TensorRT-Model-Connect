# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.x_clip.support import describe


def test_model_type_owns_ordered_video_relevance():
    support = describe(ModelMetadata(config={"model_type": "xclip"}, model_index={}))
    assert support is not None
    assert support.tasks == ("text_video_to_relevance",)
    assert support.default_task == "text_video_to_relevance"
    assert support.default_precision == "fp32"


def test_architecture_resolves_to_the_same_task():
    support = describe(ModelMetadata(config={"architectures": ["XCLIPModel"]}, model_index={}))
    assert support is not None
    assert support.default_task == "text_video_to_relevance"


def test_image_only_clip_is_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "clip"}, model_index={})) is None
    assert describe(ModelMetadata(config={"architectures": ["CLIPModel"]}, model_index={})) is None
