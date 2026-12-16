# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.llava_next_video.support import describe


def test_llava_next_video_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "llava_next_video"}, model_index={})
    )
    assert family == "llava_next_video" and support.default_task == "video_language_generation"
    assert describe(ModelMetadata(config={"model_type": "mistral"}, model_index={})) is None
