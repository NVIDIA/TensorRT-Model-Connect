# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from families.ltx_video.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_ltx_video_discovers_the_clip_and_single_frame_contracts():
    for config in ({"model_type": "ltx_video"}, {"model_type": "ltx-video"}, {}):
        index = {} if config else {"_class_name": "LTXPipeline"}
        family, result = resolve_family(ModelMetadata(config=config, model_index=index))
        assert family == "ltx_video" and result.default_task == "text_to_video"
        assert result.tasks == ("text_to_video", "text_to_image", "image_generation")
    assert describe(ModelMetadata(config={"model_type": "ltx2"},model_index={})) is None
