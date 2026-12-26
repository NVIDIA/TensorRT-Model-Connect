# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.pe_audio_video.support import describe


def test_pe_audio_video_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "pe_audio_video"}, model_index={})
    )
    assert family == "pe_audio_video" and support.default_task == "audio_video_text_embedding"
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata(config={"model_type": "pe_audio"}, model_index={})) is None
