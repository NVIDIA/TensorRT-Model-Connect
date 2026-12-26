# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.pe_audio.support import describe


def test_frame_feature_owner():
    family, support = resolve_family(
        ModelMetadata(
            config={"model_type": "pe_audio", "architectures": ["PeAudioFrameLevelModel"]},
            model_index={},
        )
    )
    assert family == "pe_audio" and support.default_task == "audio_features"
    assert support.default_precision == "fp16"
    assert (
        describe(
            ModelMetadata(
                config={"model_type": "pe_audio", "architectures": ["PeAudioModel"]}, model_index={}
            )
        )
        is None
    )
    assert describe(ModelMetadata(config={"model_type": "dac"}, model_index={})) is None
